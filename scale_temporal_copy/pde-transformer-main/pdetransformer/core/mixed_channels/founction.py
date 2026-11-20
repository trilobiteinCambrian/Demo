class MVSelfAttention(nn.Module):
    def __init__(
        self, embed_dim=768, num_heads=12,
        proj_drop=0., tau=1, cos_attn=False,
        return_cache=False, input_dim=None,
    ):
        """
        :param embed_dim: model's width
        :param num_heads: num heads of multi-head attention
        :param proj_drop: always 0 for testing
        :param tau: always 1
        :param cos_attn: always True: during attention, q and k will be L2-normalized and scaled by a head-wise learnable parameter self.scale_mul_1H11
        """
        super().__init__()
        assert embed_dim % num_heads == 0
        self.return_cache = return_cache
        self.embed_dim = embed_dim
        
        if input_dim is None:
            input_dim = embed_dim
        
        self.num_heads, self.head_dim = num_heads, embed_dim // num_heads
        self.tau, self.cos_attn = tau, cos_attn
        #决定QK如何打分
        if self.cos_attn: 
            self.scale = 1
            size = (1, self.num_heads, 1, 1)
            self.scale_mul_1H11 = nn.Parameter(torch.full(size=size, fill_value=4.0).log(), requires_grad=True)
            self.max_scale_mul = torch.log(torch.tensor(100)).item()
        else:
            self.scale = 1 / math.sqrt(self.head_dim) / self.tau
        #QKV 和输出投影
        self.mat_qkv = nn.Linear(input_dim, embed_dim * 3, bias=False)
        self.q_bias, self.v_bias = nn.Parameter(torch.zeros(embed_dim)), nn.Parameter(torch.zeros(embed_dim))
        self.register_buffer('zero_k_bias', torch.zeros(embed_dim))
        self.proj = nn.Linear(embed_dim, input_dim)
        self.proj_drop = get_dropout_layer(proj_drop)
        #缓存和初始化和开关
        self.caching = False    # kv caching: only used during inference
        self.cached_k = None    # kv caching: only used during inference
        self.cached_v = None    # kv caching: only used during inference

        # self.pad_to_multiplier = pad_to_multiplier #rope使用
        # self.rope2d_normalized_by_hw = rope2d_normalized_by_hw #rope使用
    
    def kv_caching(self, enable: bool): # kv caching: only used during inference
        self.caching = enable
        self.cached_k = None
        self.cached_v = None
        self.cached_k_cfg = None
        self.cached_v_cfg = None
    
    def clean_cfg_cache(self):
        self.cached_k_cfg = None
        self.cached_v_cfg = None
    
    # NOTE: attn_bias_or_two_vector is None during inference
    def forward(self, x, attn_bias_or_two_vector: Union[torch.Tensor, Tuple[torch.IntTensor, torch.IntTensor]], rope2d_freqs_grid=None, past_cache=None):
        """
        :param (fp32) x: shaped (B or batch_size, L or seq_length, C or hidden_dim); if seq-parallel is used, the `L` dim would be shared
        :param (fp32) attn_bias_or_two_vector: block-wise, lower-triangle matrix where 0 means visible and -inf means invisible.
        :return: shaped (B or batch_size, L or seq_length, C or hidden_dim); if seq-parallel is used, the `L` dim would be shared
        """
        # x: fp32
        B, L, _ = x.shape
        C = self.embed_dim
        
        # qkv: amp, bf16
        qkv = F.linear(input=x, weight=self.mat_qkv.weight, bias=torch.cat((self.q_bias, self.zero_k_bias, self.v_bias))).view(B, L, 3, self.num_heads, self.head_dim)  # BL3Hc
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0); L_dim = 2
        # 归一化QKV
        if self.cos_attn:   # always True
            scale_mul = self.scale_mul_1H11.clamp_max(self.max_scale_mul).exp() # 11H1 (flash), or 1H11 (not flash)
            q = F.normalize(q, dim=-1, eps=1e-12).mul(scale_mul).contiguous()   # fp32
            k = F.normalize(k, dim=-1, eps=1e-12).contiguous()                  # fp32
            v = v.contiguous()                                                  # bf16
        else:   # be contiguous, to make kernel happy
            q = q.contiguous()      # bf16
            k = k.contiguous()      # bf16
            v = v.contiguous()      # bf16

        if rope2d_freqs_grid is not None:
            q, k = apply_rotary_emb(q, k, rope2d_freqs_grid) #, freqs_cis=freqs_cis)

        if self.return_cache: 
            cached_k, cached_v = past_cache 
        else:
            cached_k, cached_v = self.cached_k, self.cached_v
        if self.caching:    # kv caching: only used during inference
            # cfg = x.shape[0] == 2
            cfg = False
            if cfg:
                k, k_cfg = k.split(1, dim=0)
                v, v_cfg = v.split(1, dim=0)
            if cached_k is None: 
                cached_k = k.clone().to(torch.bfloat16)
                cached_v = v.clone().to(torch.bfloat16)
            else: 
                k = torch.cat((cached_k, k), dim=L_dim)
                cached_k = k.clone()
                v = torch.cat((cached_v, v), dim=L_dim)
                cached_v = v.clone()
            
            if cfg:
                if self.cached_k_cfg is None: 
                    if self.caching_use_dict:
                        self.cached_k_cfg = {scale_ind: k_cfg.to(torch.bfloat16)}
                        self.cached_v_cfg = {scale_ind: v_cfg.to(torch.bfloat16)}
                    else:
                        self.cached_k_cfg = k_cfg.clone().to(torch.bfloat16)
                        self.cached_v_cfg = v_cfg.clone().to(torch.bfloat16)
                else: 
                    if self.caching_use_dict:
                        if scale_ind not in self.cached_k_cfg:
                            new_ck = k_cfg.to(torch.bfloat16) 
                            new_cv = v_cfg.to(torch.bfloat16)
                        else:
                            new_ck = torch.cat((self.cached_k_cfg[scale_ind], k_cfg.to(torch.bfloat16)), dim=L_dim)
                            new_cv = torch.cat((self.cached_v_cfg[scale_ind], v_cfg.to(torch.bfloat16)), dim=L_dim)
                        self.cached_k_cfg[scale_ind] = new_ck
                        self.cached_v_cfg[scale_ind] = new_cv
                        if self.prefix_cache:
                            k_cfg = []
                            v_cfg = []
                            for scale_ind_ in range(scale_ind+1):
                                k_cfg.append(self.cached_k_cfg[scale_ind_])
                                v_cfg.append(self.cached_v_cfg[scale_ind_])
                            k_cfg = torch.cat(k_cfg, dim=L_dim)
                            v_cfg = torch.cat(v_cfg, dim=L_dim)
                        else:
                            k_cfg = cached_k[scale_ind]
                            v_cfg = cached_v[scale_ind]
                    else:
                        k_cfg = torch.cat((self.cached_k_cfg, k_cfg), dim=L_dim)
                        self.cached_k_cfg = k_cfg.clone()
                        v_cfg = torch.cat((self.cached_v_cfg, v_cfg), dim=L_dim)
                        self.cached_v_cfg = v_cfg.clone()

        if not self.return_cache:
            self.cached_k = cached_k
            self.cached_v = cached_v

        q = q.type_as(v)
        k = k.type_as(v)
        if self.caching and cfg:
            assert B == 2
            k_cfg = k_cfg.type_as(v)
            oup1 = slow_attn(query=q[:1], key=k, value=v, scale=self.scale, attn_mask=attn_bias_or_two_vector, dropout_p=0).transpose(1, 2).reshape(1, L, C)
            oup2 = slow_attn(query=q[1:], key=k_cfg, value=v_cfg, scale=self.scale, attn_mask=attn_bias_or_two_vector, dropout_p=0).transpose(1, 2).reshape(1, L, C)
            oup = torch.cat([oup1, oup2], dim=0)
        else:
            oup = slow_attn(query=q, key=k, value=v, scale=self.scale, attn_mask=attn_bias_or_two_vector, dropout_p=0).transpose(1, 2).reshape(B, L, C)

        if self.return_cache:
            return self.proj_drop(self.proj(oup)), [cached_k, cached_v]
        else:
            return self.proj_drop(self.proj(oup))

    def extra_repr(self) -> str:
        return f'tau={self.tau}, cos_attn={self.cos_attn}'

#构造mask的相关函数
def _attn_to_all_previous(self, attn_mask: torch.Tensor, L_per_step : int, timesteps=None):
    if timesteps is None:
        timesteps = self.timesteps

    for i in range(timesteps):
        for j in range(timesteps):
            if j > i:
                attn_mask[:, :, i*L_per_step:(i+1)*L_per_step, j*L_per_step:(j+1)*L_per_step] = -torch.inf
            elif j < i:
                attn_mask[:, :, i*L_per_step:(i+1)*L_per_step, j*L_per_step:(j+1)*L_per_step] = 0.
        
    return attn_mask

def _attn_mask_markov(self, attn_mask_same_scale: torch.Tensor, attn_mask_last_scale: torch.Tensor, L_per_step : int, timesteps=None):
    if timesteps is None:
        timesteps = self.timesteps
    for i in range(timesteps):
        for j in range(timesteps):
            if j > i:
                attn_mask_last_scale[:, :, i*L_per_step:(i+1)*L_per_step, j*L_per_step:(j+1)*L_per_step] = -torch.inf
                attn_mask_same_scale[:, :, i*L_per_step:(i+1)*L_per_step, j*L_per_step:(j+1)*L_per_step] = -torch.inf
            elif j == i:
                attn_mask_last_scale[:, :, i*L_per_step:(i+1)*L_per_step, j*L_per_step:(j+1)*L_per_step] = -torch.inf
            elif j < i:
                attn_mask_same_scale[:, :, i*L_per_step:(i+1)*L_per_step, j*L_per_step:(j+1)*L_per_step] = -torch.inf
    
    attn_mask = torch.maximum(attn_mask_same_scale, attn_mask_last_scale)
    return attn_mask

def _attn_to_all_previous_low_scale(self, attn_mask_: torch.Tensor, L_per_step : int, timesteps=None):
    if timesteps is None:
        timesteps = self.timesteps
    attn_mask = torch.zeros_like(attn_mask_)
    for i in range(timesteps):
        for j in range(timesteps):
            if j > i:
                attn_mask[:, :, i*L_per_step:(i+1)*L_per_step, j*L_per_step:(j+1)*L_per_step] = -torch.inf
            else:
                attn_mask[:, :, i*L_per_step:(i+1)*L_per_step, j*L_per_step:(j+1)*L_per_step] = 0.
    attn_mask = torch.minimum(attn_mask, attn_mask_)
    return attn_mask

def _attn_to_self(self, attn_mask: torch.Tensor, L_per_step : int, timesteps=None):
    if timesteps is None:
        timesteps = self.timesteps
    for i in range(timesteps):
        for j in range(timesteps):
            if j != i:
                attn_mask[:, :, i*L_per_step:(i+1)*L_per_step, j*L_per_step:(j+1)*L_per_step] = -torch.inf
        
    return attn_mask

def precompute_rope2d_freqs_grid(dim, height, width, base=10000.0, device=None, scaling_factor=1.0):
    # split the dimension into half, one for x and one for y
    if dim % 4 != 0:
        raise ValueError("二维 RoPE 要求 head_dim 能被 4 整除")
    if height <= 0 or width <= 0 or scaling_factor <= 0:
        raise ValueError("height、width 和 scaling_factor 必须为正数")
    half_dim = dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half_dim, 2, dtype=torch.int64).float().to(device) / half_dim)) # namely theta, 1 / (10000^(i/half_dim)), i=0,2,..., half_dim-2
    # 修改：直接使用当前 latent 的 H、W。
    t_height = torch.arange(height, device=device, dtype=inv_freq.dtype)
    t_width = torch.arange(width, device=device, dtype=inv_freq.dtype)
    t_height = t_height / scaling_factor
    t_width = t_width / scaling_factor
    freqs_height = torch.outer(t_height, inv_freq)  # (max_height, dim / (1 for 1d, 2 for 2d, 3 for 3d) / 2), namely y*theta
    freqs_width = torch.outer(t_width, inv_freq)  # (max_width, dim / (1 for 1d, 2 for 2d, 3 for 3d) / 2), namely x*theta
    freqs_grid_map = torch.concat([
        freqs_height[:, None, :].expand(-1, max_width, -1), # (max_height, max_width, dim / (1 for 1d, 2 for 2d, 3 for 3d) / 2)
        freqs_width[None, :, :].expand(max_height, -1, -1), # (max_height, max_width, dim / (1 for 1d, 2 for 2d, 3 for 3d) / 2)
    ], dim=-1)  # (max_height, max_width, dim / (1 for 1d, 2 for 2d, 3 for 3d))
    freqs_grid_map = torch.stack([torch.cos(freqs_grid_map), torch.sin(freqs_grid_map)], dim=0)
    # (2, max_height, max_width, dim / (1 for 1d, 2 for 2d, 3 for 3d))
    rope2d_freqs_grid = freqs_grid_map.reshape(2, 1, 1, 1, height * width, dim // 2)
    return rope2d_freqs_grid

def apply_rotary_emb(q, k, rope2d_freqs_grid):
    qk = torch.stack((q, k), dim=0)  #(2, batch_size, heads, seq_len, head_dim)
    device_type = qk.device.type
    device_type = device_type if isinstance(device_type, str) and device_type != "mps" else "cpu"
    with torch.autocast(device_type=device_type, enabled=False):
        seq_len = qk.shape[3]
        head_dim = qk.shape[-1]
        tokens_per_frame = rope2d_freqs_grid.shape[4]

        if seq_len % tokens_per_frame != 0:
            raise ValueError("输入序列必须由完整的 latent 帧组成")
        if head_dim != 2 * rope2d_freqs_grid.shape[-1]:
            raise ValueError("Q/K 的 head_dim 与二维 RoPE 表不匹配")

        num_frames = seq_len // tokens_per_frame
        rope_cache = rope2d_freqs_grid.to(device=qk.device, dtype=torch.float32)

        # 原版在这里按尺度切片。
        # 现在每帧大小相同，直接按帧重复整张空间表。
        if num_frames > 1:
            rope_cache = rope_cache.repeat(1, 1, 1, 1, num_frames, 1)

        qk = qk.reshape(*qk.shape[:-1], -1, 2) #(2, batch_size, heads, seq_len, half_head_dim, 2)
        qk = torch.stack([
            rope_cache[0] * qk[...,0] - rope_cache[1] * qk[...,1],
            rope_cache[1] * qk[...,0] + rope_cache[0] * qk[...,1],
        ], dim=-1) # (2, batch_size, heads, seq_len, half_head_dim, 2), here stack + reshape should not be concate
        qk = qk.reshape(*qk.shape[:-2], -1) #(2, batch_size, heads, seq_len, head_dim)
        q, k = qk.unbind(dim=0) # (batch_size, heads, seq_len, head_dim)
    return q, k

def get_dropout_layer(p):
    return nn.Dropout(p, inplace=True) if p > 0 else nn.Identity()

