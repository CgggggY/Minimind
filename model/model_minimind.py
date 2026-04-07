import math, torch, torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import MoeCausalLMOutputWithPast

# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     MiniMind Config
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏

#设置模型参数
class MiniMindConfig(PretrainedConfig):
    model_type = "minimind"
    def __init__(self, hidden_size=768, num_hidden_layers=8, use_moe=False, **kwargs):
        super().__init__(**kwargs)   #**kwargs 解包字典，把其中的参数传给父类，剩下的参数子类自己处理
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.use_moe = use_moe
        self.dropout = kwargs.get("dropout", 0.0)  # 获取dropout的值，如果没有则使用默认值0.0
        self.vocab_size = kwargs.get("vocab_size", 6400)
        self.bos_token_id = kwargs.get("bos_token_id", 1)
        self.eos_token_id = kwargs.get("eos_token_id", 2)
        self.flash_attn = kwargs.get("flash_attn", True)
        self.num_attention_heads = kwargs.get("num_attention_heads", 8)
        self.num_key_value_heads = kwargs.get("num_key_value_heads", 4)
        self.head_dim = kwargs.get("head_dim", self.hidden_size // self.num_attention_heads)
        self.hidden_act = kwargs.get("hidden_act", 'silu')
        self.intermediate_size = kwargs.get("intermediate_size", math.ceil(hidden_size * math.pi / 64) * 64)
        self.max_position_embeddings = kwargs.get("max_position_embeddings", 32768)
        self.rms_norm_eps = kwargs.get("rms_norm_eps", 1e-6)
        self.rope_theta = kwargs.get("rope_theta", 1e6)
        self.inference_rope_scaling = kwargs.get("inference_rope_scaling", False)
        self.rope_scaling = {
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 16,
            "original_max_position_embeddings": 2048,
            "attention_factor": 1.0,
            "type": "yarn"
        } if self.inference_rope_scaling else None
        ### MoE specific configs (ignored if use_moe = False)
        self.num_experts = kwargs.get("num_experts", 4)
        self.num_experts_per_tok = kwargs.get("num_experts_per_tok", 1)
        self.moe_intermediate_size = kwargs.get("moe_intermediate_size", self.intermediate_size)
        self.norm_topk_prob = kwargs.get("norm_topk_prob", True)
        self.router_aux_loss_coef = kwargs.get("router_aux_loss_coef", 5e-4)

# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     MiniMind Model
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏

#RMSNorm比LN少了去中心化，计算更简单，更快
class RMSNorm(torch.nn.Module): #继承pytorch的神经网络模块，这样才知道可训练
    def __init__(self, dim: int, eps: float = 1e-5): #初始化函数，创建对象时自动调用
        super().__init__() #最后一个括号放要传给父类的参数
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) #nn.P代表这是一个需要训练的参数

    #类中的函数必须有self参数，表示对象本身
    def norm(self, x): #-1表示最后一个维度，x.size=(batch_size, seq_len, dim)
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) #x乘均方根的倒数

    def forward(self, x): #pytorch中forward是魔法函数，调用对象y=rnorm(x)时自动调用y=rnorm.forward(x)
        return (self.weight * self.norm(x.float())).type_as(x) #*是逐元素相乘，@是矩阵乘法

def precompute_freqs_cis(dim: int, end: int = int(32 * 1024), rope_base: float = 1e6, rope_scaling: dict = None):
    #freqs是频率θ=(100000的2i/d次方的倒数)，且是torch.tensor类型
    freqs, attn_factor = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)), 1.0
    if rope_scaling is not None: # YaRN: f'(i) = f(i)((1-γ) + γ/s), where γ∈[0,1] is linear ramp
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("original_max_position_embeddings", 2048), rope_scaling.get("factor", 16),
            rope_scaling.get("beta_fast", 32.0), rope_scaling.get("beta_slow", 1.0), rope_scaling.get("attention_factor", 1.0)
        )
        if end / orig_max > 1.0:
            inv_dim = lambda b: (dim * math.log(orig_max / (b * 2 * math.pi))) / (2 * math.log(rope_base))
            low, high = max(math.floor(inv_dim(beta_fast)), 0), min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1)
            ramp = torch.clamp((torch.arange(dim // 2, device=freqs.device).float() - low) / max(high - low, 0.001), 0, 1)
            freqs = freqs * (1 - ramp + ramp / factor)
    t = torch.arange(end, device=freqs.device) #end是最大长度，device是设备，freqs.device是freqs的设备
    freqs = torch.outer(t, freqs).float() #outer是外积，a竖过来，b横过来，两两相乘，结果size为(end, dim)，不是叉积
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor
    return freqs_cos, freqs_sin

def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1): #RoPE旋转位置编码
    #这里使用的不是标准的RoPE，和llama的实现一致
    #“维度排布约定”不同：[a1​,b1​,a2​,b2​]（minimind） & [a1​,a2​,b1​,b2​](RoFormer)
    def rotate_half(x): return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)
    # q1=q1*cos(theta)-q2*sin(theta), q2=q1*sin(theta)+q2*cos(theta)
    q_embed = ((q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))).to(q.dtype)
    k_embed = ((k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))).to(k.dtype)
    return q_embed, k_embed

def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor: #为GQA做准备，把kv头进行复制扩展
    bs, slen, num_key_value_heads, head_dim = x.shape #batch_size, seq_len
    if n_rep == 1: return x
    #none表示插入一个维度，expend把kv头进行复制扩展，KV0, KV0, KV1, KV1, KV2, KV2 ...
    return (x[:, :, :, None, :].expand(bs, slen, num_key_value_heads, n_rep, head_dim).reshape(bs, slen, num_key_value_heads * n_rep, head_dim))

class Attention(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.num_key_value_heads = config.num_attention_heads if config.num_key_value_heads is None else config.num_key_value_heads
        self.n_local_heads = config.num_attention_heads
        self.n_local_kv_heads = self.num_key_value_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = config.head_dim
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention') and config.flash_attn

    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        bsz, seq_len, _ = x.shape
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim) #把总的矩阵拆成多头
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xq, xk = self.q_norm(xq), self.k_norm(xk)
        cos, sin = position_embeddings
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)

        if past_key_value is not None: #如果使用cache，则把xk和xv拼接到past_key_value中
            xk = torch.cat([past_key_value[0], xk], dim=1) #按照第1个维度拼接，即seq_len维度
            xv = torch.cat([past_key_value[1], xv], dim=1)
        past_kv = (xk, xv) if use_cache else None #如果使用cache，就把这次的保存起来下次用
        
        #transpose(1, 2)表示把第1个维度（多头）和第2个维度（seq_len）交换，repeat_kv把kv头进行复制扩展
        xq, xk, xv = (xq.transpose(1, 2), repeat_kv(xk, self.n_rep).transpose(1, 2), repeat_kv(xv, self.n_rep).transpose(1, 2))

        if self.flash and (seq_len > 1) and (past_key_value is None) and (attention_mask is None or torch.all(attention_mask == 1)):
            output = F.scaled_dot_product_attention(xq, xk, xv, dropout_p=self.dropout if self.training else 0.0, is_causal=True)

        else:
            scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores[:, :, :, -seq_len:] += torch.full((seq_len, seq_len), float("-inf"), device=scores.device).triu(1) #triu(1)表示上三角矩阵，加上掩码
            if attention_mask is not None: scores += (1.0 - attention_mask.unsqueeze(1).unsqueeze(2)) * -1e9 #这里的mask是padding mask
            output = self.attn_dropout(F.softmax(scores.float(), dim=-1).type_as(xq)) @ xv #dim=-1表示最后一个维度，即seq_len维度
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1) #把heads和seq_len维度交换，再把最后两个维度heads/head_dim合并，得到bsz, seq_len, hidden_size
        output = self.resid_dropout(self.o_proj(output)) #！transformer两次dropout，一次是丢弃注意力权重，一次是丢弃输出
        return output, past_kv

class FeedForward(nn.Module): #swiglu激活函数
    def __init__(self, config: MiniMindConfig, intermediate_size: int = None):
        #intermediate_size是中间层的维度，默认是4倍hidden_size
        super().__init__()
        intermediate_size = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act] #act2fn是激活函数字典，这里使用silu

    def forward(self, x): #门控*上行=下行
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

class MOEFeedForward(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = nn.ModuleList([FeedForward(config, intermediate_size=config.moe_intermediate_size) for _ in range(config.num_experts)])
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        batch_size, seq_len, hidden_dim = x.shape
        x_flat = x.view(-1, hidden_dim)
        scores = F.softmax(self.gate(x_flat), dim=-1)
        topk_weight, topk_idx = torch.topk(scores, k=self.config.num_experts_per_tok, dim=-1, sorted=False)
        if self.config.norm_topk_prob: topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
        y = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):
            mask = (topk_idx == i)
            if mask.any():
                token_idx = mask.any(dim=-1).nonzero().flatten()
                weight = topk_weight[mask].view(-1, 1)
                y.index_add_(0, token_idx, (expert(x_flat[token_idx]) * weight).to(y.dtype))
            elif self.training:
                y[0, 0] += 0 * sum(p.sum() for p in expert.parameters())
        if self.training and self.config.router_aux_loss_coef > 0:
            load = F.one_hot(topk_idx, self.config.num_experts).float().mean(0)
            self.aux_loss = (load * scores.mean(0)).sum() * self.config.num_experts * self.config.router_aux_loss_coef
        else:
            self.aux_loss = scores.new_zeros(1).squeeze()
        return y.view(batch_size, seq_len, hidden_dim)

class MiniMindBlock(nn.Module): #transformer block
    def __init__(self, layer_id: int, config: MiniMindConfig):
        super().__init__()
        self.self_attn = Attention(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = FeedForward(config) if not config.use_moe else MOEFeedForward(config)

    def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        residual = hidden_states
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings,
            past_key_value, use_cache, attention_mask
        ) #先做归一化，再注意力
        hidden_states += residual #再残差连接
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states)) #再归一化，再ffn，最后残差连接
        return hidden_states, present_key_value

class MiniMindModel(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        self.vocab_size, self.num_hidden_layers = config.vocab_size, config.num_hidden_layers
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([MiniMindBlock(l, config) for l in range(self.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        freqs_cos, freqs_sin = precompute_freqs_cis(dim=config.head_dim, end=config.max_position_embeddings, rope_base=config.rope_theta, rope_scaling=config.rope_scaling)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, **kwargs):
        #input_ids: (batch_size, seq_length)，token还没经过embedding，还是id表示
        #attention_mask: (batch_size, seq_length)，1表示不掩码，0表示掩码
        batch_size, seq_length = input_ids.shape
        if hasattr(past_key_values, 'layers'): past_key_values = None #hasattr(object, name)，判断object是否有name属性
        past_key_values = past_key_values or [None] * len(self.layers)
        #past_key_values[0][0]形状是(batch_size, past_len),.shape[1]是第二维长度，即past_len
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0
        #embed从[batch_size, seq_length]变成[batch_size, seq_length, hidden_size]
        hidden_states = self.dropout(self.embed_tokens(input_ids))
        #从预先算好的cos/sin表中取出这一段token需要的位置编码
        position_embeddings = (self.freqs_cos[start_pos:start_pos + seq_length], self.freqs_sin[start_pos:start_pos + seq_length])
        presents = []
        #zip把两个对象按位置配对，打包成一个元组，每一层对应一层的past_key_value
        for layer, past_key_value in zip(self.layers, past_key_values):
            hidden_states, present = layer(
                hidden_states,
                position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask
            )
            presents.append(present)
        hidden_states = self.norm(hidden_states)
        #isinstance(a, b)，判断a是否为b的实例，如果是计算aux_loss
        #hidden_states.表示生成和其同设备同数据类型的，new_zeros继承得到形状为1的0，squeeze变成标量，即0（为了安全sum）
        #sum([],a)表示把列表中的所有元素相加，a是初始值，不加a默认是0
        aux_loss = sum([l.mlp.aux_loss for l in self.layers if isinstance(l.mlp, MOEFeedForward)], hidden_states.new_zeros(1).squeeze())

        return hidden_states, presents, aux_loss

class MiniMindForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = MiniMindConfig
    def __init__(self, config: MiniMindConfig = None):#冒号后表示类型，等号后表示默认值
        self.config = config or MiniMindConfig()
        super().__init__(self.config)
        #model用于将输入的token序列转换为隐藏状态，即hidden_states
        self.model = MiniMindModel(self.config)
        #lm_head用于将隐藏状态转换为logits，即预测下一个token的概率
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        #embedding和lm_head共享权重，同一个矩阵
        self.model.embed_tokens.weight = self.lm_head.weight
    
    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, logits_to_keep=0, labels=None, **kwargs):
        hidden_states, past_key_values, aux_loss = self.model(input_ids, attention_mask, past_key_values, use_cache, **kwargs)
        #slice_indices是切片索引，logits_to_keep取0就是全保留（训练阶段），取1(-1)就是取最后一个token的logits（推理阶段）
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        #训练阶段，logits形状为(batch_size, seq_len, vocab_size)
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        loss = None
        if labels is not None:
            #训练时logits和label的移位
            x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()
            #ignore_index=-100表示忽略-100这个标签，往往是我们不希望训练的token
            loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)
        return MoeCausalLMOutputWithPast(loss=loss, aux_loss=aux_loss, logits=logits, past_key_values=past_key_values, hidden_states=hidden_states)
    
    #at pytorch告诉他这是推理模式，不计算梯度，是新版的with torch.no_grad():
    #是import torch自带的功能
    @torch.inference_mode()
    def generate(self, inputs=None, attention_mask=None, max_new_tokens=8192, temperature=0.85, top_p=0.85, top_k=50, eos_token_id=2, streamer=None, use_cache=True, num_return_sequences=1, do_sample=True, repetition_penalty=1.0, **kwargs): #kwargs是一个存储无限数量参数的dict，来源于用户调用时的其他参数
        #repeat复制多份，将来可以从一个输入采样多种输出
        input_ids = kwargs.pop("input_ids", inputs).repeat(num_return_sequences, 1)
        attention_mask = attention_mask.repeat(num_return_sequences, 1) if attention_mask is not None else None
        past_key_values = kwargs.pop("past_key_values", None)
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        if streamer: streamer.put(input_ids.cpu()) #实现实时输出
        for _ in range(max_new_tokens):
            past_len = past_key_values[0][0].shape[1] if past_key_values else 0
            outputs = self.forward(input_ids[:, past_len:], attention_mask, past_key_values, use_cache=use_cache, **kwargs)

            #扩大attention_mask，要增加一圈，.shape[0]表示每个batch都要扩大，后面的1表示追加一个位置，new_ones表示元素是1，cat在最后一维seq_len。综上可送到下一次forward的attention计算
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones(attention_mask.shape[0], 1)], -1) if attention_mask is not None else None

            logits = outputs.logits[:, -1, :] / temperature 
            #e指数函数底数越大差距越大，除以T，若T大于1则差距变小，更加平均；若T小于1则差距变大，更加极端
            #且注意推理的时候logits只取最后一个token的logits，和下面top_k有联系
            
            #惩罚重复类型
            if repetition_penalty != 1.0:
                #.shape[0]一个样本一个处理，logits[i,]把这个样本对应的label先拿出来
                #torch.unique(input_ids[i])类似于set去重，把已出现过的token_id放在集合里面，恰好是logits第二维度的索引，把这些类的得分除以一个大于一的数，让重复类型概率变低
                for i in range(input_ids.shape[0]): logits[i, torch.unique(input_ids[i])] /= repetition_penalty

            #避免生成低质量token
            if top_k > 0: 
                #torch.topk()返回一个元组（tensor_values, tensor_indices），[0]把第一个tensor取出来，[...,-1]把第k个的得分取出来，最终形状是(batch_size, 1)
                #logits < ...是广播机制，逐位置比较，返回一个bool矩阵，logits[]把true（小于阈值）的token的得分设为-inf
                logits[logits < torch.topk(logits, top_k)[0][..., -1, None]] = -float('inf')

            #避免生成低质量token（和top_k一起用）
            if top_p < 1.0:
                #sort是魔法函数，返回两个tensor，第一个是排序后的值，第二个是排序后的索引
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                #cumsum是累加函数，得到一个向量，逐元素比大小，若大于top_p，则把对应位置设为True（表示要mask），得到一个同维度bool矩阵
                mask = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
                #将临界的保留（设置为false），实现方法是后移一个单位，并把最大概率置零
                mask[..., 1:], mask[..., 0] = mask[..., :-1].clone(), 0
                #scatter是魔法函数，把mask按照sorted_indices的顺序，放在logits的对应位置，true的位置置为-inf
                logits[mask.scatter(1, sorted_indices, mask)] = -float('inf')
            #如果使用采样法就用概率分布，否则贪心采样
            next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1) if do_sample else torch.argmax(logits, dim=-1, keepdim=True)
            
            if eos_token_id is not None: 
                #torch.where(condition, x, y)，若condition为True，则返回x，否则返回y
                #unsqueeze(-1)在最后增加一个维度，变成[Batch_size, 1]，逐个元素判断，为true则取tensor A中的对应元素，否则取next_token中对应元素，最终得到[Batch_size, 1]的next_token
                next_token = torch.where(finished.unsqueeze(-1), next_token.new_full((next_token.shape[0], 1), eos_token_id), next_token)

            #更新input_ids，把新token拼接到后面
            input_ids = torch.cat([input_ids, next_token], dim=-1)

            #更新past_key_values
            past_key_values = outputs.past_key_values if use_cache else None
            if streamer: streamer.put(next_token.cpu())

            #更新finished
            if eos_token_id is not None:
                #|=是位或赋值，相当于finished = finished | next_token.squeeze(-1).eq(eos_token_id)，如果原本是false，则变为true；如果原本是true，则不变
                finished |= next_token.squeeze(-1).eq(eos_token_id)
                #如果所有样本都生成结束，则退出循环
                if finished.all(): break
        if streamer: streamer.end()
        #如果需要返回kv cache，则返回ids+kv cache
        if kwargs.get("return_kv"): return {'generated_ids': input_ids, 'past_kv': past_key_values}
        return input_ids