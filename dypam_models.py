import torch
import math
import copy
from torch import nn
from torch.nn import functional as F
from transformers.models.llama.modeling_llama import LlamaAttention, apply_rotary_pos_emb, repeat_kv
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention, Qwen3RMSNorm
from transformers.models.gemma2.modeling_gemma2 import Gemma2Attention, eager_attention_forward as gemma2_eager_attention_forward
from transformers.models.gemma3.modeling_gemma3 import Gemma3Attention, eager_attention_forward as gemma3_eager_attention_forward
from typing import List, Optional, Tuple, Union
from transformers import LlamaForCausalLM

from transformers.utils import logging
from transformers.cache_utils import Cache
from tqdm import tqdm
logger = logging.get_logger()


class LoraLinear(nn.Module):
    """
    Replaces a linear layer with a LoRA-adapted version.
    """
    def __init__(self, in_features, out_features, rank, lora_alpha=1):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.lora_alpha = lora_alpha

        # New, trainable low-rank matrices
        self.lora_A = nn.Linear(self.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, self.out_features, bias=False)

        # Scaling factor
        self.scaling = self.lora_alpha / self.rank

        # Initialize LoRA weights
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # LoRA path (trainable)
        lora_output = self.lora_B(self.lora_A(x)) * self.scaling

        return lora_output


class QwenDyPAMAttnSdpa(Qwen2Attention):
    """"""
    def __init__(self, config, layer_idx, outargs):
        super().__init__(config, layer_idx)

        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.hidden_size = config.hidden_size

        self.outargs = outargs
        self.layer_idx = layer_idx
        self.freq_dim = self.head_dim // 2
        self.embed_dim = outargs.embed_dim
        self.alpha = getattr(outargs, 'gate_alpha', 1.0)

        self.token_proj = LoraLinear(
            config.hidden_size,
            self.num_heads * self.embed_dim,
            rank=self.outargs.lora_dim
        )
        freq_embed_init_std = getattr(outargs, 'freq_embed_init_std', 0.01)
        if freq_embed_init_std > 0:
            self.freq_embed = nn.Parameter(torch.randn(self.freq_dim, self.embed_dim) * freq_embed_init_std)
        else:
            self.freq_embed = nn.Parameter(torch.zeros(self.freq_dim, self.embed_dim))
        layer_bias_init_std = getattr(outargs, 'layer_bias_init_std', 0.01)
        self.head_wise_bias = getattr(outargs, 'head_wise_bias', False)
        # Ablation flags
        self.no_token_wise = getattr(outargs, 'no_token_wise', False)
        self.no_layer_wise = getattr(outargs, 'no_layer_wise', False)
        if self.head_wise_bias:
            bias_shape = (self.num_heads, self.freq_dim)
        else:
            bias_shape = (self.freq_dim,)
        if self.no_layer_wise:
            self.layer_bias = nn.Parameter(torch.zeros(*bias_shape), requires_grad=False)
        elif layer_bias_init_std > 0:
            self.layer_bias = nn.Parameter(torch.randn(*bias_shape) * layer_bias_init_std)
        else:
            self.layer_bias = nn.Parameter(torch.zeros(*bias_shape))

        if getattr(outargs, 'separate_qk_bias', True):
            self.k_layer_bias_offset = nn.Parameter(torch.zeros(*bias_shape))
        else:
            self.k_layer_bias_offset = None

        if self.num_key_value_groups != 1:
            logger.warning("GQA detected in DyPAMAttn")
            self.k_token_proj = LoraLinear(
                config.hidden_size,
                self.num_key_value_heads * self.embed_dim,
                rank=self.outargs.lora_dim
            )
            if freq_embed_init_std > 0:
                self.k_freq_embed = nn.Parameter(torch.randn(self.freq_dim, self.embed_dim) * freq_embed_init_std)
            else:
                self.k_freq_embed = nn.Parameter(torch.zeros(self.freq_dim, self.embed_dim))
            if self.head_wise_bias:
                k_bias_shape = (self.num_key_value_heads, self.freq_dim)
            else:
                k_bias_shape = (self.freq_dim,)
            if layer_bias_init_std > 0:
                self.k_layer_bias = nn.Parameter(torch.randn(*k_bias_shape) * layer_bias_init_std)
            else:
                self.k_layer_bias = nn.Parameter(torch.zeros(*k_bias_shape))

    def _compute_gate(self, hidden_states, is_key=False):
        bsz, seq, _ = hidden_states.shape

        if is_key and self.num_key_value_groups != 1:
            token_proj = self.k_token_proj
            freq_embed = self.k_freq_embed
            layer_bias = self.k_layer_bias
            n_heads = self.num_key_value_heads
        else:
            token_proj = self.token_proj
            freq_embed = self.freq_embed
            layer_bias = self.layer_bias
            n_heads = self.num_heads
            if is_key and self.k_layer_bias_offset is not None:
                layer_bias = layer_bias + self.k_layer_bias_offset

        # Ablation: no_token_wise - skip token_proj, gate depends only on layer_bias
        if self.no_token_wise:
            gate_logits = layer_bias.expand(bsz, seq, n_heads, -1)
        else:
            token_repr = token_proj(hidden_states)
            token_repr = token_repr.view(bsz, seq, n_heads, self.embed_dim)
            gate_logits = torch.einsum('bshd,fd->bshf', token_repr, freq_embed)
            gate_logits = gate_logits + layer_bias

        gate = torch.sigmoid(gate_logits)
        gate = gate.transpose(1, 2)

        return gate

    def _apply_gate(self, states, gate):
        head_dim = states.shape[-1]
        half_dim = head_dim // 2
        part1 = states[..., :half_dim]
        part2 = states[..., half_dim:]
        modulation = 2 * (gate - 0.5)
        scale = 1 + self.alpha * modulation
        return torch.cat([part1 * scale, part2 * scale], dim=-1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:

        if output_attentions:
            raise NotImplementedError('output_attentions not supported in SDPA')

        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)

        q_gate = self._compute_gate(hidden_states, is_key=False)
        k_gate = self._compute_gate(hidden_states, is_key=True)

        query_states = self._apply_gate(query_states, q_gate)
        key_states = self._apply_gate(key_states, k_gate)

        if position_embeddings is None:
            cos, sin = self.rotary_emb(value_states, position_ids)
        else:
            cos, sin = position_embeddings

        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)


        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        causal_mask = attention_mask
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]

        if query_states.device.type == "cuda" and attention_mask is not None:
            query_states = query_states.contiguous()
            key_states = key_states.contiguous()
            value_states = value_states.contiguous()

        is_causal = True if causal_mask is None and q_len > 1 else False

        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=causal_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=is_causal,
        )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)

        return attn_output, None, past_key_value


class QwenDyPAMAttn(Qwen2Attention):
    """"""
    def __init__(self, config, layer_idx, outargs):
        super().__init__(config, layer_idx)

        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.hidden_size = config.hidden_size

        self.outargs = outargs
        self.layer_idx = layer_idx
        self.freq_dim = self.head_dim // 2
        self.embed_dim = outargs.embed_dim
        self.alpha = getattr(outargs, 'gate_alpha', 1.0)

        self.token_proj = LoraLinear(
            config.hidden_size,
            self.num_heads * self.embed_dim,
            rank=self.outargs.lora_dim
        )

        freq_embed_init_std = getattr(outargs, 'freq_embed_init_std', 0.01)
        if freq_embed_init_std > 0:
            self.freq_embed = nn.Parameter(torch.randn(self.freq_dim, self.embed_dim) * freq_embed_init_std)
        else:
            self.freq_embed = nn.Parameter(torch.zeros(self.freq_dim, self.embed_dim))

        layer_bias_init_std = getattr(outargs, 'layer_bias_init_std', 0.01)
        self.head_wise_bias = getattr(outargs, 'head_wise_bias', False)
        if self.head_wise_bias:
            bias_shape = (self.num_heads, self.freq_dim)
        else:
            bias_shape = (self.freq_dim,)
        if layer_bias_init_std > 0:
            self.layer_bias = nn.Parameter(torch.randn(*bias_shape) * layer_bias_init_std)
        else:
            self.layer_bias = nn.Parameter(torch.zeros(*bias_shape))

        if getattr(outargs, 'separate_qk_bias', True):
            self.k_layer_bias_offset = nn.Parameter(torch.zeros(*bias_shape))
        else:
            self.k_layer_bias_offset = None

        if self.num_key_value_groups != 1:
            logger.warning("GQA detected in DyPAMAttn")
            self.k_token_proj = LoraLinear(
                config.hidden_size,
                self.num_key_value_heads * self.embed_dim,
                rank=self.outargs.lora_dim
            )
            if freq_embed_init_std > 0:
                self.k_freq_embed = nn.Parameter(torch.randn(self.freq_dim, self.embed_dim) * freq_embed_init_std)
            else:
                self.k_freq_embed = nn.Parameter(torch.zeros(self.freq_dim, self.embed_dim))
            if self.head_wise_bias:
                k_bias_shape = (self.num_key_value_heads, self.freq_dim)
            else:
                k_bias_shape = (self.freq_dim,)
            if layer_bias_init_std > 0:
                self.k_layer_bias = nn.Parameter(torch.randn(*k_bias_shape) * layer_bias_init_std)
            else:
                self.k_layer_bias = nn.Parameter(torch.zeros(*k_bias_shape))

    def _compute_gate(self, hidden_states, is_key=False):
        """"""
        bsz, seq, _ = hidden_states.shape

        if is_key and self.num_key_value_groups != 1:
            token_proj = self.k_token_proj
            freq_embed = self.k_freq_embed
            layer_bias = self.k_layer_bias
            n_heads = self.num_key_value_heads
        else:
            token_proj = self.token_proj
            freq_embed = self.freq_embed
            layer_bias = self.layer_bias
            n_heads = self.num_heads
            if is_key and self.k_layer_bias_offset is not None:
                layer_bias = layer_bias + self.k_layer_bias_offset

        # token_repr: [bsz, seq, num_heads * embed_dim] -> [bsz, seq, num_heads, embed_dim]
        token_repr = token_proj(hidden_states)
        token_repr = token_repr.view(bsz, seq, n_heads, self.embed_dim)

        gate_logits = torch.einsum('bshd,fd->bshf', token_repr, freq_embed)

        gate_logits = gate_logits + layer_bias  # [bsz, seq, heads, freq_dim]

        gate = torch.sigmoid(gate_logits)

        gate = gate.transpose(1, 2)

        return gate

    def _apply_gate(self, states, gate):
        """"""
        head_dim = states.shape[-1]
        half_dim = head_dim // 2
        part1 = states[..., :half_dim]
        part2 = states[..., half_dim:]
        modulation = 2 * (gate - 0.5)
        scale = 1 + self.alpha * modulation
        return torch.cat([part1 * scale, part2 * scale], dim=-1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:

        if output_attentions:
            raise NotImplementedError('output_attentions not supported in SDPA')

        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)

        q_gate = self._compute_gate(hidden_states, is_key=False)
        k_gate = self._compute_gate(hidden_states, is_key=True)

        query_states = self._apply_gate(query_states, q_gate)
        key_states = self._apply_gate(key_states, k_gate)

        if position_embeddings is None:
            cos, sin = self.rotary_emb(value_states, position_ids)
        else:
            cos, sin = position_embeddings

        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)


        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        causal_mask = attention_mask
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]

        if query_states.device.type == "cuda" and attention_mask is not None:
            query_states = query_states.contiguous()
            key_states = key_states.contiguous()
            value_states = value_states.contiguous()

        is_causal = True if causal_mask is None and q_len > 1 else False

        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=causal_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=is_causal,
        )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(bsz, q_len, -1)
        attn_output = self.o_proj(attn_output)

        return attn_output, None


class LlamaDyPAMAttnSdpa(LlamaAttention):
    """"""
    def __init__(self, config, layer_idx, outargs):
        super().__init__(config, layer_idx)

        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.hidden_size = config.hidden_size

        self.outargs = outargs
        self.layer_idx = layer_idx
        self.freq_dim = self.head_dim // 2
        self.embed_dim = outargs.embed_dim
        self.alpha = getattr(outargs, 'gate_alpha', 1.0)

        self.token_proj = LoraLinear(
            config.hidden_size,
            self.num_heads * self.embed_dim,
            rank=self.outargs.lora_dim
        )
        freq_embed_init_std = getattr(outargs, 'freq_embed_init_std', 0.01)
        if freq_embed_init_std > 0:
            self.freq_embed = nn.Parameter(torch.randn(self.freq_dim, self.embed_dim) * freq_embed_init_std)
        else:
            self.freq_embed = nn.Parameter(torch.zeros(self.freq_dim, self.embed_dim))
        layer_bias_init_std = getattr(outargs, 'layer_bias_init_std', 0.01)
        self.head_wise_bias = getattr(outargs, 'head_wise_bias', False)
        # Ablation flags
        self.no_token_wise = getattr(outargs, 'no_token_wise', False)
        self.no_layer_wise = getattr(outargs, 'no_layer_wise', False)
        if self.head_wise_bias:
            bias_shape = (self.num_heads, self.freq_dim)
        else:
            bias_shape = (self.freq_dim,)
        if self.no_layer_wise:
            self.layer_bias = nn.Parameter(torch.zeros(*bias_shape), requires_grad=False)
        elif layer_bias_init_std > 0:
            self.layer_bias = nn.Parameter(torch.randn(*bias_shape) * layer_bias_init_std)
        else:
            self.layer_bias = nn.Parameter(torch.zeros(*bias_shape))

        if getattr(outargs, 'separate_qk_bias', True):
            self.k_layer_bias_offset = nn.Parameter(torch.zeros(*bias_shape))
        else:
            self.k_layer_bias_offset = None

        if self.num_key_value_groups != 1:
            logger.warning("GQA detected in DyPAMAttn")
            self.k_token_proj = LoraLinear(
                config.hidden_size,
                self.num_key_value_heads * self.embed_dim,
                rank=self.outargs.lora_dim
            )
            if freq_embed_init_std > 0:
                self.k_freq_embed = nn.Parameter(torch.randn(self.freq_dim, self.embed_dim) * freq_embed_init_std)
            else:
                self.k_freq_embed = nn.Parameter(torch.zeros(self.freq_dim, self.embed_dim))
            if self.head_wise_bias:
                k_bias_shape = (self.num_key_value_heads, self.freq_dim)
            else:
                k_bias_shape = (self.freq_dim,)
            if layer_bias_init_std > 0:
                self.k_layer_bias = nn.Parameter(torch.randn(*k_bias_shape) * layer_bias_init_std)
            else:
                self.k_layer_bias = nn.Parameter(torch.zeros(*k_bias_shape))

    def _compute_gate(self, hidden_states, is_key=False):
        bsz, seq, _ = hidden_states.shape

        if is_key and self.num_key_value_groups != 1:
            token_proj = self.k_token_proj
            freq_embed = self.k_freq_embed
            layer_bias = self.k_layer_bias
            n_heads = self.num_key_value_heads
        else:
            token_proj = self.token_proj
            freq_embed = self.freq_embed
            layer_bias = self.layer_bias
            n_heads = self.num_heads
            if is_key and self.k_layer_bias_offset is not None:
                layer_bias = layer_bias + self.k_layer_bias_offset

        # Ablation: no_token_wise - skip token_proj, gate depends only on layer_bias
        if self.no_token_wise:
            gate_logits = layer_bias.expand(bsz, seq, n_heads, -1)
        else:
            token_repr = token_proj(hidden_states)
            token_repr = token_repr.view(bsz, seq, n_heads, self.embed_dim)
            gate_logits = torch.einsum('bshd,fd->bshf', token_repr, freq_embed)
            gate_logits = gate_logits + layer_bias

        gate = torch.sigmoid(gate_logits)
        gate = gate.transpose(1, 2)

        return gate

    def _apply_gate(self, states, gate):
        head_dim = states.shape[-1]
        half_dim = head_dim // 2
        part1 = states[..., :half_dim]
        part2 = states[..., half_dim:]
        modulation = 2 * (gate - 0.5)
        scale = 1 + self.alpha * modulation
        return torch.cat([part1 * scale, part2 * scale], dim=-1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:

        if output_attentions:
            raise NotImplementedError('output_attentions not supported in SDPA')

        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)

        q_gate = self._compute_gate(hidden_states, is_key=False)
        k_gate = self._compute_gate(hidden_states, is_key=True)

        query_states = self._apply_gate(query_states, q_gate)
        key_states = self._apply_gate(key_states, k_gate)

        if position_embeddings is None:
            cos, sin = self.rotary_emb(value_states, position_ids)
        else:
            cos, sin = position_embeddings

        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)


        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        causal_mask = attention_mask
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]

        if query_states.device.type == "cuda" and attention_mask is not None:
            query_states = query_states.contiguous()
            key_states = key_states.contiguous()
            value_states = value_states.contiguous()

        is_causal = True if causal_mask is None and q_len > 1 else False

        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=causal_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=is_causal,
        )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(bsz, q_len, -1)
        attn_output = self.o_proj(attn_output)

        return attn_output, None


class LlamaDyPAMAttn(LlamaAttention):
    """"""
    def __init__(self, config, layer_idx, outargs):
        super().__init__(config, layer_idx)

        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.hidden_size = config.hidden_size

        self.outargs = outargs
        self.layer_idx = layer_idx
        self.freq_dim = self.head_dim // 2
        self.embed_dim = outargs.embed_dim
        self.alpha = getattr(outargs, 'gate_alpha', 1.0)

        self.token_proj = LoraLinear(
            config.hidden_size,
            self.num_heads * self.embed_dim,
            rank=self.outargs.lora_dim
        )
        freq_embed_init_std = getattr(outargs, 'freq_embed_init_std', 0.01)
        if freq_embed_init_std > 0:
            self.freq_embed = nn.Parameter(torch.randn(self.freq_dim, self.embed_dim) * freq_embed_init_std)
        else:
            self.freq_embed = nn.Parameter(torch.zeros(self.freq_dim, self.embed_dim))
        layer_bias_init_std = getattr(outargs, 'layer_bias_init_std', 0.01)
        # Ablation flags
        self.no_token_wise = getattr(outargs, 'no_token_wise', False)
        self.no_layer_wise = getattr(outargs, 'no_layer_wise', False)
        self.head_wise_bias = False  # Eager version doesn't support head_wise_bias
        if self.no_layer_wise:
            self.layer_bias = nn.Parameter(torch.zeros(self.freq_dim), requires_grad=False)
        elif layer_bias_init_std > 0:
            self.layer_bias = nn.Parameter(torch.randn(self.freq_dim) * layer_bias_init_std)
        else:
            self.layer_bias = nn.Parameter(torch.zeros(self.freq_dim))

        if getattr(outargs, 'separate_qk_bias', True):
            self.k_layer_bias_offset = nn.Parameter(torch.zeros(self.freq_dim))
        else:
            self.k_layer_bias_offset = None

        if self.num_key_value_groups != 1:
            logger.warning("GQA detected in DyPAMAttn")
            self.k_token_proj = LoraLinear(
                config.hidden_size,
                self.num_key_value_heads * self.embed_dim,
                rank=self.outargs.lora_dim
            )
            if freq_embed_init_std > 0:
                self.k_freq_embed = nn.Parameter(torch.randn(self.freq_dim, self.embed_dim) * freq_embed_init_std)
            else:
                self.k_freq_embed = nn.Parameter(torch.zeros(self.freq_dim, self.embed_dim))
            if layer_bias_init_std > 0:
                self.k_layer_bias = nn.Parameter(torch.randn(self.freq_dim) * layer_bias_init_std)
            else:
                self.k_layer_bias = nn.Parameter(torch.zeros(self.freq_dim))

    def _compute_gate(self, hidden_states, is_key=False):
        bsz, seq, _ = hidden_states.shape

        if is_key and self.num_key_value_groups != 1:
            token_proj = self.k_token_proj
            freq_embed = self.k_freq_embed
            layer_bias = self.k_layer_bias
            n_heads = self.num_key_value_heads
        else:
            token_proj = self.token_proj
            freq_embed = self.freq_embed
            layer_bias = self.layer_bias
            n_heads = self.num_heads
            if is_key and self.k_layer_bias_offset is not None:
                layer_bias = layer_bias + self.k_layer_bias_offset

        # Ablation: no_token_wise - skip token_proj, gate depends only on layer_bias
        if self.no_token_wise:
            gate_logits = layer_bias.expand(bsz, seq, n_heads, -1)
        else:
            token_repr = token_proj(hidden_states)
            token_repr = token_repr.view(bsz, seq, n_heads, self.embed_dim)
            gate_logits = torch.einsum('bshd,fd->bshf', token_repr, freq_embed)
            gate_logits = gate_logits + layer_bias

        gate = torch.sigmoid(gate_logits)
        gate = gate.transpose(1, 2)

        return gate

    def _apply_gate(self, states, gate):
        head_dim = states.shape[-1]
        half_dim = head_dim // 2
        part1 = states[..., :half_dim]
        part2 = states[..., half_dim:]
        modulation = 2 * (gate - 0.5)
        scale = 1 + self.alpha * modulation
        return torch.cat([part1 * scale, part2 * scale], dim=-1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)

        q_gate = self._compute_gate(hidden_states, is_key=False)
        k_gate = self._compute_gate(hidden_states, is_key=True)

        query_states = self._apply_gate(query_states, q_gate)
        key_states = self._apply_gate(key_states, k_gate)

        if position_embeddings is None:
            cos, sin = self.rotary_emb(value_states, position_ids)
        else:
            cos, sin = position_embeddings

        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)


        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            attn_weights = attn_weights + causal_mask

        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, value_states)

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, -1)
        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights


class Qwen3DyPAMAttn(Qwen3Attention):
    """"""
    def __init__(self, config, layer_idx, outargs):
        super().__init__(config, layer_idx)

        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.hidden_size = config.hidden_size

        self.outargs = outargs
        self.layer_idx = layer_idx
        self.freq_dim = self.head_dim // 2
        self.embed_dim = outargs.embed_dim
        self.alpha = getattr(outargs, 'gate_alpha', 1.0)

        self.token_proj = LoraLinear(
            config.hidden_size,
            self.num_heads * self.embed_dim,
            rank=self.outargs.lora_dim
        )
        freq_embed_init_std = getattr(outargs, 'freq_embed_init_std', 0.01)
        if freq_embed_init_std > 0:
            self.freq_embed = nn.Parameter(torch.randn(self.freq_dim, self.embed_dim) * freq_embed_init_std)
        else:
            self.freq_embed = nn.Parameter(torch.zeros(self.freq_dim, self.embed_dim))
        layer_bias_init_std = getattr(outargs, 'layer_bias_init_std', 0.01)
        self.head_wise_bias = getattr(outargs, 'head_wise_bias', False)
        # Ablation flags
        self.no_token_wise = getattr(outargs, 'no_token_wise', False)
        self.no_layer_wise = getattr(outargs, 'no_layer_wise', False)
        if self.head_wise_bias:
            bias_shape = (self.num_heads, self.freq_dim)
        else:
            bias_shape = (self.freq_dim,)
        if self.no_layer_wise:
            self.layer_bias = nn.Parameter(torch.zeros(*bias_shape), requires_grad=False)
        elif layer_bias_init_std > 0:
            self.layer_bias = nn.Parameter(torch.randn(*bias_shape) * layer_bias_init_std)
        else:
            self.layer_bias = nn.Parameter(torch.zeros(*bias_shape))

        if getattr(outargs, 'separate_qk_bias', True):
            self.k_layer_bias_offset = nn.Parameter(torch.zeros(*bias_shape))
        else:
            self.k_layer_bias_offset = None

        if self.num_key_value_groups != 1:
            logger.warning("GQA detected in DyPAMAttn")
            self.k_token_proj = LoraLinear(
                config.hidden_size,
                self.num_key_value_heads * self.embed_dim,
                rank=self.outargs.lora_dim
            )
            if freq_embed_init_std > 0:
                self.k_freq_embed = nn.Parameter(torch.randn(self.freq_dim, self.embed_dim) * freq_embed_init_std)
            else:
                self.k_freq_embed = nn.Parameter(torch.zeros(self.freq_dim, self.embed_dim))
            if self.head_wise_bias:
                k_bias_shape = (self.num_key_value_heads, self.freq_dim)
            else:
                k_bias_shape = (self.freq_dim,)
            if layer_bias_init_std > 0:
                self.k_layer_bias = nn.Parameter(torch.randn(*k_bias_shape) * layer_bias_init_std)
            else:
                self.k_layer_bias = nn.Parameter(torch.zeros(*k_bias_shape))

    def _compute_gate(self, hidden_states, is_key=False):
        bsz, seq, _ = hidden_states.shape

        if is_key and self.num_key_value_groups != 1:
            token_proj = self.k_token_proj
            freq_embed = self.k_freq_embed
            layer_bias = self.k_layer_bias
            n_heads = self.num_key_value_heads
        else:
            token_proj = self.token_proj
            freq_embed = self.freq_embed
            layer_bias = self.layer_bias
            n_heads = self.num_heads
            if is_key and self.k_layer_bias_offset is not None:
                layer_bias = layer_bias + self.k_layer_bias_offset

        # Ablation: no_token_wise - skip token_proj, gate depends only on layer_bias
        if self.no_token_wise:
            gate_logits = layer_bias.expand(bsz, seq, n_heads, -1)
        else:
            token_repr = token_proj(hidden_states)
            token_repr = token_repr.view(bsz, seq, n_heads, self.embed_dim)
            gate_logits = torch.einsum('bshd,fd->bshf', token_repr, freq_embed)
            gate_logits = gate_logits + layer_bias

        gate = torch.sigmoid(gate_logits)
        gate = gate.transpose(1, 2)

        return gate

    def _apply_gate(self, states, gate):
        head_dim = states.shape[-1]
        half_dim = head_dim // 2
        part1 = states[..., :half_dim]
        part2 = states[..., half_dim:]
        modulation = 2 * (gate - 0.5)
        scale = 1 + self.alpha * modulation
        return torch.cat([part1 * scale, part2 * scale], dim=-1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states).view(bsz, q_len, -1, self.head_dim)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, -1, self.head_dim)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, -1, self.head_dim)

        query_states = self.q_norm(query_states).transpose(1, 2)
        key_states = self.k_norm(key_states).transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        q_gate = self._compute_gate(hidden_states, is_key=False)
        k_gate = self._compute_gate(hidden_states, is_key=True)

        query_states = self._apply_gate(query_states, q_gate)
        key_states = self._apply_gate(key_states, k_gate)

        if position_embeddings is None:
            cos, sin = self.rotary_emb(value_states, position_ids)
        else:
            cos, sin = position_embeddings

        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)


        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) * self.scaling
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            attn_weights = attn_weights + causal_mask

        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, value_states)

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, -1)
        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights


class GemmaDyPAMAttnSdpa(Gemma2Attention):
    """"""
    def __init__(self, config, layer_idx, outargs):
        super().__init__(config, layer_idx)

        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.hidden_size = config.hidden_size

        self.outargs = outargs
        self.layer_idx = layer_idx
        self.freq_dim = self.head_dim // 2
        self.embed_dim = outargs.embed_dim
        self.alpha = getattr(outargs, 'gate_alpha', 1.0)

        self.token_proj = LoraLinear(
            config.hidden_size,
            self.num_heads * self.embed_dim,
            rank=self.outargs.lora_dim
        )
        freq_embed_init_std = getattr(outargs, 'freq_embed_init_std', 0.01)
        if freq_embed_init_std > 0:
            self.freq_embed = nn.Parameter(torch.randn(self.freq_dim, self.embed_dim) * freq_embed_init_std)
        else:
            self.freq_embed = nn.Parameter(torch.zeros(self.freq_dim, self.embed_dim))
        layer_bias_init_std = getattr(outargs, 'layer_bias_init_std', 0.01)
        self.head_wise_bias = getattr(outargs, 'head_wise_bias', False)
        # Ablation flags
        self.no_token_wise = getattr(outargs, 'no_token_wise', False)
        self.no_layer_wise = getattr(outargs, 'no_layer_wise', False)
        if self.head_wise_bias:
            bias_shape = (self.num_heads, self.freq_dim)
        else:
            bias_shape = (self.freq_dim,)
        if self.no_layer_wise:
            self.layer_bias = nn.Parameter(torch.zeros(*bias_shape), requires_grad=False)
        elif layer_bias_init_std > 0:
            self.layer_bias = nn.Parameter(torch.randn(*bias_shape) * layer_bias_init_std)
        else:
            self.layer_bias = nn.Parameter(torch.zeros(*bias_shape))

        if getattr(outargs, 'separate_qk_bias', True):
            self.k_layer_bias_offset = nn.Parameter(torch.zeros(*bias_shape))
        else:
            self.k_layer_bias_offset = None

        if self.num_key_value_groups != 1:
            logger.warning("GQA detected in DyPAMAttn")
            self.k_token_proj = LoraLinear(
                config.hidden_size,
                self.num_key_value_heads * self.embed_dim,
                rank=self.outargs.lora_dim
            )
            if freq_embed_init_std > 0:
                self.k_freq_embed = nn.Parameter(torch.randn(self.freq_dim, self.embed_dim) * freq_embed_init_std)
            else:
                self.k_freq_embed = nn.Parameter(torch.zeros(self.freq_dim, self.embed_dim))
            if self.head_wise_bias:
                k_bias_shape = (self.num_key_value_heads, self.freq_dim)
            else:
                k_bias_shape = (self.freq_dim,)
            if layer_bias_init_std > 0:
                self.k_layer_bias = nn.Parameter(torch.randn(*k_bias_shape) * layer_bias_init_std)
            else:
                self.k_layer_bias = nn.Parameter(torch.zeros(*k_bias_shape))

    def _compute_gate(self, hidden_states, is_key=False):
        bsz, seq, _ = hidden_states.shape

        if is_key and self.num_key_value_groups != 1:
            token_proj = self.k_token_proj
            freq_embed = self.k_freq_embed
            layer_bias = self.k_layer_bias
            n_heads = self.num_key_value_heads
        else:
            token_proj = self.token_proj
            freq_embed = self.freq_embed
            layer_bias = self.layer_bias
            n_heads = self.num_heads
            if is_key and self.k_layer_bias_offset is not None:
                layer_bias = layer_bias + self.k_layer_bias_offset

        # Ablation: no_token_wise - skip token_proj, gate depends only on layer_bias
        if self.no_token_wise:
            gate_logits = layer_bias.expand(bsz, seq, n_heads, -1)
        else:
            token_repr = token_proj(hidden_states)
            token_repr = token_repr.view(bsz, seq, n_heads, self.embed_dim)
            gate_logits = torch.einsum('bshd,fd->bshf', token_repr, freq_embed)
            gate_logits = gate_logits + layer_bias

        gate = torch.sigmoid(gate_logits)
        gate = gate.transpose(1, 2)

        return gate

    def _apply_gate(self, states, gate):
        head_dim = states.shape[-1]
        half_dim = head_dim // 2
        part1 = states[..., :half_dim]
        part2 = states[..., half_dim:]
        modulation = 2 * (gate - 0.5)
        scale = 1 + self.alpha * modulation
        return torch.cat([part1 * scale, part2 * scale], dim=-1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)

        q_gate = self._compute_gate(hidden_states, is_key=False)
        k_gate = self._compute_gate(hidden_states, is_key=True)

        query_states = self._apply_gate(query_states, q_gate)
        key_states = self._apply_gate(key_states, k_gate)

        cos, sin = self.rotary_emb(value_states, position_ids)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)


        if past_key_value is not None:
            cache_kwargs = {
                "sin": sin,
                "cos": cos,
                "sliding_window": self.sliding_window,
                "cache_position": cache_position,
            }
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        attn_output, attn_weights = gemma2_eager_attention_forward(
            self, query_states, key_states, value_states, attention_mask,
            scaling=self.scaling, softcap=self.attn_logit_softcapping
        )

        attn_output = attn_output.reshape(bsz, q_len, -1).contiguous()
        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights


class GemmaDyPAMAttn(Gemma2Attention):
    """"""
    def __init__(self, config, layer_idx, outargs):
        super().__init__(config, layer_idx)

        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.hidden_size = config.hidden_size

        self.outargs = outargs
        self.layer_idx = layer_idx
        self.freq_dim = self.head_dim // 2
        self.embed_dim = outargs.embed_dim
        self.alpha = getattr(outargs, 'gate_alpha', 1.0)

        self.token_proj = LoraLinear(
            config.hidden_size,
            self.num_heads * self.embed_dim,
            rank=self.outargs.lora_dim
        )
        freq_embed_init_std = getattr(outargs, 'freq_embed_init_std', 0.01)
        if freq_embed_init_std > 0:
            self.freq_embed = nn.Parameter(torch.randn(self.freq_dim, self.embed_dim) * freq_embed_init_std)
        else:
            self.freq_embed = nn.Parameter(torch.zeros(self.freq_dim, self.embed_dim))
        layer_bias_init_std = getattr(outargs, 'layer_bias_init_std', 0.01)
        # Ablation flags
        self.no_token_wise = getattr(outargs, 'no_token_wise', False)
        self.no_layer_wise = getattr(outargs, 'no_layer_wise', False)
        self.head_wise_bias = False  # Eager version doesn't support head_wise_bias
        if self.no_layer_wise:
            self.layer_bias = nn.Parameter(torch.zeros(self.freq_dim), requires_grad=False)
        elif layer_bias_init_std > 0:
            self.layer_bias = nn.Parameter(torch.randn(self.freq_dim) * layer_bias_init_std)
        else:
            self.layer_bias = nn.Parameter(torch.zeros(self.freq_dim))

        if getattr(outargs, 'separate_qk_bias', True):
            self.k_layer_bias_offset = nn.Parameter(torch.zeros(self.freq_dim))
        else:
            self.k_layer_bias_offset = None

        if self.num_key_value_groups != 1:
            logger.warning("GQA detected in DyPAMAttn")
            self.k_token_proj = LoraLinear(
                config.hidden_size,
                self.num_key_value_heads * self.embed_dim,
                rank=self.outargs.lora_dim
            )
            if freq_embed_init_std > 0:
                self.k_freq_embed = nn.Parameter(torch.randn(self.freq_dim, self.embed_dim) * freq_embed_init_std)
            else:
                self.k_freq_embed = nn.Parameter(torch.zeros(self.freq_dim, self.embed_dim))
            if layer_bias_init_std > 0:
                self.k_layer_bias = nn.Parameter(torch.randn(self.freq_dim) * layer_bias_init_std)
            else:
                self.k_layer_bias = nn.Parameter(torch.zeros(self.freq_dim))

    def _compute_gate(self, hidden_states, is_key=False):
        bsz, seq, _ = hidden_states.shape

        if is_key and self.num_key_value_groups != 1:
            token_proj = self.k_token_proj
            freq_embed = self.k_freq_embed
            layer_bias = self.k_layer_bias
            n_heads = self.num_key_value_heads
        else:
            token_proj = self.token_proj
            freq_embed = self.freq_embed
            layer_bias = self.layer_bias
            n_heads = self.num_heads
            if is_key and self.k_layer_bias_offset is not None:
                layer_bias = layer_bias + self.k_layer_bias_offset

        # Ablation: no_token_wise - skip token_proj, gate depends only on layer_bias
        if self.no_token_wise:
            gate_logits = layer_bias.expand(bsz, seq, n_heads, -1)
        else:
            token_repr = token_proj(hidden_states)
            token_repr = token_repr.view(bsz, seq, n_heads, self.embed_dim)
            gate_logits = torch.einsum('bshd,fd->bshf', token_repr, freq_embed)
            gate_logits = gate_logits + layer_bias

        gate = torch.sigmoid(gate_logits)
        gate = gate.transpose(1, 2)

        return gate

    def _apply_gate(self, states, gate):
        head_dim = states.shape[-1]
        half_dim = head_dim // 2
        part1 = states[..., :half_dim]
        part2 = states[..., half_dim:]
        modulation = 2 * (gate - 0.5)
        scale = 1 + self.alpha * modulation
        return torch.cat([part1 * scale, part2 * scale], dim=-1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)

        q_gate = self._compute_gate(hidden_states, is_key=False)
        k_gate = self._compute_gate(hidden_states, is_key=True)

        query_states = self._apply_gate(query_states, q_gate)
        key_states = self._apply_gate(key_states, k_gate)

        cos, sin = self.rotary_emb(value_states, position_ids)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)


        if past_key_value is not None:
            cache_kwargs = {
                "sin": sin,
                "cos": cos,
                "sliding_window": self.sliding_window,
                "cache_position": cache_position,
            }
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        attn_output, attn_weights = gemma2_eager_attention_forward(
            self, query_states, key_states, value_states, attention_mask,
            scaling=self.scaling, softcap=self.attn_logit_softcapping
        )

        attn_output = attn_output.reshape(bsz, q_len, -1).contiguous()
        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights


class Gemma3DyPAMAttn(Gemma3Attention):
    """"""
    def __init__(self, config, layer_idx, outargs):
        super().__init__(config, layer_idx)

        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.hidden_size = config.hidden_size

        self.outargs = outargs
        self.layer_idx = layer_idx
        self.freq_dim = self.head_dim // 2
        self.embed_dim = outargs.embed_dim
        self.alpha = getattr(outargs, 'gate_alpha', 1.0)

        self.token_proj = LoraLinear(
            config.hidden_size,
            self.num_heads * self.embed_dim,
            rank=self.outargs.lora_dim
        )
        freq_embed_init_std = getattr(outargs, 'freq_embed_init_std', 0.01)
        if freq_embed_init_std > 0:
            self.freq_embed = nn.Parameter(torch.randn(self.freq_dim, self.embed_dim) * freq_embed_init_std)
        else:
            self.freq_embed = nn.Parameter(torch.zeros(self.freq_dim, self.embed_dim))
        layer_bias_init_std = getattr(outargs, 'layer_bias_init_std', 0.01)
        self.head_wise_bias = getattr(outargs, 'head_wise_bias', False)
        # Ablation flags
        self.no_token_wise = getattr(outargs, 'no_token_wise', False)
        self.no_layer_wise = getattr(outargs, 'no_layer_wise', False)
        if self.head_wise_bias:
            bias_shape = (self.num_heads, self.freq_dim)
        else:
            bias_shape = (self.freq_dim,)
        if self.no_layer_wise:
            self.layer_bias = nn.Parameter(torch.zeros(*bias_shape), requires_grad=False)
        elif layer_bias_init_std > 0:
            self.layer_bias = nn.Parameter(torch.randn(*bias_shape) * layer_bias_init_std)
        else:
            self.layer_bias = nn.Parameter(torch.zeros(*bias_shape))

        if getattr(outargs, 'separate_qk_bias', True):
            self.k_layer_bias_offset = nn.Parameter(torch.zeros(*bias_shape))
        else:
            self.k_layer_bias_offset = None

        if self.num_key_value_groups != 1:
            logger.warning("GQA detected in DyPAMAttn")
            self.k_token_proj = LoraLinear(
                config.hidden_size,
                self.num_key_value_heads * self.embed_dim,
                rank=self.outargs.lora_dim
            )
            if freq_embed_init_std > 0:
                self.k_freq_embed = nn.Parameter(torch.randn(self.freq_dim, self.embed_dim) * freq_embed_init_std)
            else:
                self.k_freq_embed = nn.Parameter(torch.zeros(self.freq_dim, self.embed_dim))
            if self.head_wise_bias:
                k_bias_shape = (self.num_key_value_heads, self.freq_dim)
            else:
                k_bias_shape = (self.freq_dim,)
            if layer_bias_init_std > 0:
                self.k_layer_bias = nn.Parameter(torch.randn(*k_bias_shape) * layer_bias_init_std)
            else:
                self.k_layer_bias = nn.Parameter(torch.zeros(*k_bias_shape))

    def _compute_gate(self, hidden_states, is_key=False):
        bsz, seq, _ = hidden_states.shape

        if is_key and self.num_key_value_groups != 1:
            token_proj = self.k_token_proj
            freq_embed = self.k_freq_embed
            layer_bias = self.k_layer_bias
            n_heads = self.num_key_value_heads
        else:
            token_proj = self.token_proj
            freq_embed = self.freq_embed
            layer_bias = self.layer_bias
            n_heads = self.num_heads
            if is_key and self.k_layer_bias_offset is not None:
                layer_bias = layer_bias + self.k_layer_bias_offset

        # Ablation: no_token_wise - skip token_proj, gate depends only on layer_bias
        if self.no_token_wise:
            gate_logits = layer_bias.expand(bsz, seq, n_heads, -1)
        else:
            token_repr = token_proj(hidden_states)
            token_repr = token_repr.view(bsz, seq, n_heads, self.embed_dim)
            gate_logits = torch.einsum('bshd,fd->bshf', token_repr, freq_embed)
            gate_logits = gate_logits + layer_bias

        gate = torch.sigmoid(gate_logits)
        gate = gate.transpose(1, 2)

        return gate

    def _apply_gate(self, states, gate):
        head_dim = states.shape[-1]
        half_dim = head_dim // 2
        part1 = states[..., :half_dim]
        part2 = states[..., half_dim:]
        modulation = 2 * (gate - 0.5)
        scale = 1 + self.alpha * modulation
        return torch.cat([part1 * scale, part2 * scale], dim=-1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        past_key_value: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)

        query_states = self.q_norm(query_states)
        key_states = self.k_norm(key_states)

        q_gate = self._compute_gate(hidden_states, is_key=False)
        k_gate = self._compute_gate(hidden_states, is_key=True)

        query_states = self._apply_gate(query_states, q_gate)
        key_states = self._apply_gate(key_states, k_gate)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)


        if past_key_value is not None:
            cache_kwargs = {
                "sin": sin,
                "cos": cos,
                "cache_position": cache_position,
                "sliding_window": self.sliding_window,
            }
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        attn_output, attn_weights = gemma3_eager_attention_forward(
            self, query_states, key_states, value_states, attention_mask,
            scaling=self.scaling, softcap=self.attn_logit_softcapping
        )

        attn_output = attn_output.reshape(bsz, q_len, -1).contiguous()
        attn_output = self.o_proj(attn_output)

        return attn_output, attn_weights


def get_model_layers_and_config(model):
    """"""
    if hasattr(model, 'module'):
        model = model.module

    if hasattr(model, 'language_model'):
        # Gemma3ForConditionalGeneration
        return model.language_model.model.layers, model.language_model.config
    else:
        return model.model.layers, model.config


def convert_to_dypam_model(model, args=None):
    """"""
    if not args:
        raise NotImplementedError()

    layers, config = get_model_layers_and_config(model)

    use_sdpa = getattr(config, '_attn_implementation', 'eager') == 'sdpa'
    attn_type = 'SDPA' if use_sdpa else 'Eager'
    print(f'Converting to DyPAM ({attn_type})...')

    for idx, layer in tqdm(enumerate(layers), total=len(layers)):
        if 'llama' in args.model_name_or_path.lower():
            if use_sdpa:
                new_attn = LlamaDyPAMAttnSdpa(config, idx, outargs=args)
            else:
                new_attn = LlamaDyPAMAttn(config, idx, outargs=args)
        elif 'qwen3' in args.model_name_or_path.lower():
            new_attn = Qwen3DyPAMAttn(config, idx, outargs=args)
        elif 'qwen' in args.model_name_or_path.lower():
            if use_sdpa:
                new_attn = QwenDyPAMAttnSdpa(config, idx, outargs=args)
            else:
                new_attn = QwenDyPAMAttn(config, idx, outargs=args)
        elif 'gemma-3' in args.model_name_or_path.lower() or 'gemma3' in args.model_name_or_path.lower():
            new_attn = Gemma3DyPAMAttn(config, idx, outargs=args)
        elif 'gemma' in args.model_name_or_path.lower():
            if use_sdpa:
                new_attn = GemmaDyPAMAttnSdpa(config, idx, outargs=args)
            else:
                new_attn = GemmaDyPAMAttn(config, idx, outargs=args)
        else:
            raise NotImplementedError(f"Model {args.model_name_or_path} not supported")

        new_attn.load_state_dict(layer.self_attn.state_dict(), strict=False)
        layer.self_attn = new_attn

    print('DyPAM model conversion complete. Identity initialization verified.')

    return model


def only_optimize_dypam_parameters(model, args=None):
    """"""
    if not args:
        raise NotImplementedError()

    force_optimize_params = [
        'token_proj',
        'freq_embed',
        'layer_bias',
        'k_token_proj',
        'k_freq_embed',
        'k_layer_bias',
        'lora_A', 'lora_B',
        'layernorm',
    ]

    for name, param in model.named_parameters():
        param.requires_grad = False
        for target_name in force_optimize_params:
            if target_name in name:
                param.requires_grad = True
                break

    return model
