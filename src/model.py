import math
import torch
import torch.nn as nn
from transformers.models.bert.modeling_bert import BertEncoder
from transformers.models.bert.modeling_bert import BertConfig

def timestep_embedding(timesteps, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
    ).to(device=timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding
class DModel(nn.Module):
    def __init__(self):
        super(DModel, self).__init__()
        self.vocab_size = 23
        self.input_channels = 8
        self.model_channels = 128
        self.out_channels = 8
        self.num_class = 2
        self.time_embed_dim = self.model_channels * 6
        self.channel_mult = (1, 2, 2, 2)
        self.num_res_blocks = 2
        self.drop_out = 0.1
        self.max_length = 32
        self.word_embedding = nn.Embedding(self.vocab_size,self.input_channels,padding_idx=2)
        self.control_embedding = nn.Embedding(self.num_class,self.time_embed_dim)
        self.lm_head = nn.Linear(self.input_channels,self.vocab_size)
        with torch.no_grad():
            self.lm_head.weight = self.word_embedding.weight
        self.time_embed = nn.Sequential(
            nn.Linear(self.model_channels,self.time_embed_dim),
            nn.SiLU(),
            nn.Linear(self.time_embed_dim,self.time_embed_dim)
        )
        config = BertConfig()
        config._attn_implementation = "eager"
        config.hidden_dropout_prob = self.drop_out
        config.vocab_size = self.vocab_size
        config.max_position_embeddings = self.max_length
        self.input_up_proj = nn.Sequential(nn.Linear(self.input_channels, config.hidden_size),
                                           nn.Tanh(), nn.Linear(config.hidden_size, config.hidden_size))
        self.input_transformers = BertEncoder(config)
        self.register_buffer("position_ids", torch.arange(config.max_position_embeddings).expand((1, -1)))
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.output_down_proj = nn.Sequential(nn.Linear(config.hidden_size, config.hidden_size),
                                              nn.Tanh(), nn.Linear(config.hidden_size, self.out_channels))
    def forward(self,x,timesteps,control = None):
        emb = self.time_embed(timestep_embedding(timesteps,self.model_channels))
        if control != None:
            emb = emb + self.control_embedding(control)
        emb_x = self.input_up_proj(x)
        seq_length = x.size(1)
        position_ids = self.position_ids[:, : seq_length]
        emb_inputs = self.position_embeddings(position_ids) + emb_x + emb.unsqueeze(1).expand(-1, seq_length, -1)
        emb_inputs = self.dropout(self.LayerNorm(emb_inputs))
        input_trans_hidden_states = self.input_transformers(emb_inputs).last_hidden_state
        h = self.output_down_proj(input_trans_hidden_states)
        h = h.type(x.dtype)
        return h
        
    def get_embed(self,x):
        return self.word_embedding(x)
    def get_logits(self, hidden_repr):
        return self.lm_head(hidden_repr)
