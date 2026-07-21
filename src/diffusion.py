from signal import pause
from tkinter import N
import torch
import torch as th
from src.model import DModel
from functools import partial

import numpy as np


def betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)
def get_named_beta_schedule(num_diffusion_timesteps):
    return betas_for_alpha_bar(num_diffusion_timesteps,lambda t: 1-np.sqrt(t + 0.0001),)
def _extract_into_tensor(arr, timesteps, broadcast_shape):
    """
    Extract values from a 1-D numpy array for a batch of indices.

    :param arr: the 1-D numpy array.
    :param timesteps: a tensor of indices into the array to extract.
    :param broadcast_shape: a larger shape of K dimensions with the batch
                            dimension equal to the length of timesteps.
    :return: a tensor of shape [batch_size, 1, ...] where the shape has K dims.
    """
    res = th.from_numpy(arr).to(device=timesteps.device)[timesteps].float()
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res.expand(broadcast_shape)
def denoised_fn_round(model, text_emb):
    down_proj_emb = model.weight
    old_shape = text_emb.shape
    old_device = text_emb.device
    def get_efficient_knn(down_proj_emb, text_emb, dist='l2'):
        if dist == 'l2':
            emb_norm = (down_proj_emb**2).sum(-1).view(-1, 1) #vocab
            text_emb_t = th.transpose(text_emb.view(-1, text_emb.size(-1)), 0, 1) #d, bsz*seqlen
            arr_norm = (text_emb ** 2).sum(-1).view(-1, 1) #bsz*seqlen, 1
            dist = emb_norm + arr_norm.transpose(0, 1) - 2.0 * th.mm(down_proj_emb, text_emb_t) #(vocab, d) x (d, bsz*seqlen)
            dist = th.clamp(dist, 0.0, np.inf)
        topk_out = th.topk(-dist, k=1, dim=0)
        return topk_out.values, topk_out.indices
    def get_knn(down_proj_emb, text_emb, dist='l2'):
        if dist == 'l2':
            adjacency = down_proj_emb.unsqueeze(1).expand(-1, text_emb.size(0), -1) - text_emb.unsqueeze(0).expand(
                down_proj_emb.size(0), -1, -1)
            adjacency = -th.norm(adjacency, dim=-1)
        topk_out = th.topk(adjacency, k=1, dim=0)
        return topk_out.values, topk_out.indices

    dist = 'l2'
    if len(text_emb.shape) > 2:
        text_emb = text_emb.reshape(-1, text_emb.size(-1))
    else:
        text_emb = text_emb
    val, indices = get_efficient_knn(down_proj_emb,
                           text_emb.to(down_proj_emb.device), dist=dist)
    rounded_tokens = indices[0]
    new_embeds = model(rounded_tokens).view(old_shape).to(old_device)
    return new_embeds
class MyDiffusion():
    def __init__(self,num_timesteps,betas):
        self.betas = betas
        alphas = 1.0 - betas
        self.alphas_cumprod = np.cumprod(alphas, axis=0)
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1])
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = np.log(1.0 - self.alphas_cumprod)
        self.posterior_variance = (betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod))
        self.posterior_log_variance_clipped = np.log(np.append(self.posterior_variance[1], self.posterior_variance[1:]))
        self.num_timesteps = num_timesteps
        self.smoothl1loss = th.nn.SmoothL1Loss()
        self.crossentropyloss = th.nn.CrossEntropyLoss()
        self.posterior_mean_coef1 = (
            betas * np.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev)
            * np.sqrt(alphas)
            / (1.0 - self.alphas_cumprod)
        )
        self.cond_weight = torch.tensor([[0.83317686],
 [0.83317686],
 [0.1       ],
 [0.79354582],
 [0.81900757],
 [0.79420744],
 [0.74616184],
 [0.734503  ],
 [0.82757663],
 [0.88961151],
 [0.91572866],
 [0.82595043],
 [1.        ],
 [0.9252566 ],
 [0.80131069],
 [0.9967112 ],
 [0.94128373],
 [0.86307935],
 [0.95144401],
 [0.99823757],
 [0.95969757],
 [0.88265493],
 [0.93417161]],dtype=torch.float32).reshape([23]).cuda()
        self.nocond_weight = torch.tensor([[0.80258894],
 [0.80258894],
 [0.1       ],
 [0.72435035],
 [0.76842458],
 [0.80858642],
 [0.74720698],
 [0.7375219 ],
 [0.81479694],
 [0.74402139],
 [0.71682042],
 [0.66882335],
 [0.77744607],
 [0.8335803 ],
 [0.79261052],
 [0.74141876],
 [0.747326  ],
 [0.79622314],
 [1.        ],
 [0.76393755],
 [0.86575762],
 [0.92258918],
 [0.90362369]],dtype=torch.float32).reshape([23]).cuda()
        # print(self.cond_weight)
        # print(self.nocond_weight)

    def q_sample(self, x_start, t, noise=None):
        """
        Diffuse the data for a given number of diffusion steps.
        In other words, sample from q(x_t | x_0).
        :param x_start: the initial data batch.
        :param t: the number of diffusion steps (minus 1). Here, 0 means one step.
        :param noise: if specified, the split-out normal noise.
        :return: A noisy version of x_start.
        """
        if noise is None:
            noise = th.randn_like(x_start)
        assert noise.shape == x_start.shape
        return (
            _extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + _extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
            * noise
        )
    def get_x_start(self, x_start_mean, std):
        noise = th.randn_like(x_start_mean)
        assert noise.shape == x_start_mean.shape
        return (x_start_mean + std * noise)
    def _scale_timesteps(self, t):
        return t.float() * (1000.0 / self.num_timesteps)
    def token_discrete_loss(self, x_t, get_logits, input_ids):
        reshaped_x_t = x_t
        logits = get_logits(reshaped_x_t)
        loss_fct = th.nn.CrossEntropyLoss(reduction = 'none',weight=self.cond_weight)
        decoder_nll = loss_fct(logits.view(-1, logits.size(-1)), input_ids.view(-1)).view(input_ids.shape)
        decoder_nll = decoder_nll.mean(dim=-1)
        return decoder_nll
    def token_discrete_loss_nocond(self, x_t, get_logits, input_ids):
        reshaped_x_t = x_t
        logits = get_logits(reshaped_x_t)
        loss_fct = th.nn.CrossEntropyLoss(reduction = 'none',weight=self.nocond_weight)
        decoder_nll = loss_fct(logits.view(-1, logits.size(-1)), input_ids.view(-1)).view(input_ids.shape)
        decoder_nll = decoder_nll.mean(dim=-1)
        return decoder_nll
    def q_mean_variance(self, x_start, t):
        """
        Get the distribution q(x_t | x_0).

        :param x_start: the [N x C x ...] tensor of noiseless inputs.
        :param t: the number of diffusion steps (minus 1). Here, 0 means one step.
        :return: A tuple (mean, variance, log_variance), all of x_start's shape.
        """
        mean = (
            _extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
        )
        variance = _extract_into_tensor(1.0 - self.alphas_cumprod, t, x_start.shape)
        log_variance = _extract_into_tensor(
            self.log_one_minus_alphas_cumprod, t, x_start.shape
        )
        return mean, variance, log_variance

    def cal_loss(self,model,x_0,t,condition = None):

        x_start_mean = model.get_embed(x_0)

        std = _extract_into_tensor(self.sqrt_one_minus_alphas_cumprod,th.tensor([0]).to(x_start_mean.device),x_start_mean.shape)

        x_start = self.get_x_start(x_start_mean, std)

        noise = th.randn_like(x_start_mean)

        get_logits = model.get_logits

        x_t = self.q_sample(x_start, t, noise=noise)

        model_output = model(x_t, self._scale_timesteps(t),condition)

        target = x_start

        assert model_output.shape == target.shape == x_start.shape

        mes_loss = mean_flat((target - model_output) ** 2)

        t0_mask = (t == 0)

        t0_loss = mean_flat((x_start_mean - model_output) ** 2)

        mes_loss = th.where(t0_mask, t0_loss, mes_loss)

        if condition == None:
            decoder_nll = self.token_discrete_loss_nocond(x_start, get_logits, x_0)
        else:
            decoder_nll = self.token_discrete_loss(x_start, get_logits, x_0)

        loss = mes_loss + decoder_nll
        return loss

    def q_posterior_mean_variance(self, x_start, x_t, t):
        """
        Compute the mean and variance of the diffusion posterior:
            q(x_{t-1} | x_t, x_0)
        """
        assert x_start.shape == x_t.shape
        posterior_mean = (
            _extract_into_tensor(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + _extract_into_tensor(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = _extract_into_tensor(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = _extract_into_tensor(
            self.posterior_log_variance_clipped, t, x_t.shape
        )
        assert (
            posterior_mean.shape[0]
            == posterior_variance.shape[0]
            == posterior_log_variance_clipped.shape[0]
            == x_start.shape[0]
        )
        return posterior_mean, posterior_variance, posterior_log_variance_clipped
    def p_mean_variance(
        self, model, x, t, clip_denoised=True, denoised_fn=None, cond = None
    ):
        """
        Apply the model to get p(x_{t-1} | x_t), as well as a prediction of
        the initial x, x_0.

        :param model: the model, which takes a signal and a batch of timesteps
                      as input.
        :param x: the [N x C x ...] tensor at time t.
        :param t: a 1-D Tensor of timesteps.
        :param clip_denoised: if True, clip the denoised signal into [-1, 1].
        :param denoised_fn: if not None, a function which applies to the
            x_start prediction before it is used to sample. Applies before
            clip_denoised.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :return: a dict with the following keys:
                 - 'mean': the model mean output.
                 - 'variance': the model variance output.
                 - 'log_variance': the log of 'variance'.
                 - 'pred_xstart': the prediction for x_0.
        """
        B, C = x.size(0), x.size(-1)
        assert t.shape == (B,)

        model_output = model(x, self._scale_timesteps(t), cond)
        model_variance, model_log_variance = (self.posterior_variance,self.posterior_log_variance_clipped)
        model_variance = _extract_into_tensor(model_variance, t, x.shape)
        model_log_variance = _extract_into_tensor(model_log_variance, t, x.shape)

        def process_xstart(x):
            if denoised_fn is not None:
                x = denoised_fn(x)
            if clip_denoised:
                return x.clamp(-1, 1)
            return x

        pred_xstart = process_xstart(model_output)
        model_mean, _, _ = self.q_posterior_mean_variance(x_start=pred_xstart, x_t=x, t=t)
        assert (model_mean.shape == model_log_variance.shape == pred_xstart.shape == x.shape)
        return {
            "mean": model_mean,
            "variance": model_variance,
            "log_variance": model_log_variance,
            "pred_xstart": pred_xstart,
        }
    def p_sample(self, model, x, t, clip_denoised=False, denoised_fn=None,cond = None):
        """
        Sample x_{t-1} from the model at the given timestep.
        :param model: the model to sample from.
        :param x: the current tensor at x_{t-1}.
        :param t: the value of t, starting at 0 for the first diffusion step.
        :param clip_denoised: if True, clip the x_start prediction to [-1, 1].
        :param denoised_fn: if not None, a function which applies to the
            x_start prediction before it is used to sample.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :return: a dict containing the following keys:
                 - 'sample': a random sample from the model.
                 - 'pred_xstart': a prediction of x_0.
        """
        out = self.p_mean_variance(
            model,
            x,
            t,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            cond=cond
        )
        noise = th.randn_like(x)
        nonzero_mask = ((t != 0).float().view(-1, *([1] * (len(x.shape) - 1))))
        sample = out["mean"] + nonzero_mask * th.exp(0.5 * out["log_variance"]) * noise
        return {"sample": sample, "pred_xstart": out["pred_xstart"],'greedy_mean':out["mean"], 'out':out}

    
    def p_sample_loop_progressive_infill(self,model,shape,denoised_fn=None,cond = None):
        assert isinstance(shape, (tuple, list))
        img = th.randn(*shape).cuda()
        indices = list(range(self.num_timesteps))[::-1]
        for i in indices:
            t = th.tensor([i] * shape[0]).cuda()
            with th.no_grad():
                out = self.p_sample(
                    model,
                    img,
                    t,
                    clip_denoised = False,
                    denoised_fn = denoised_fn,
                    cond=cond
                )
                img = out["sample"]
                out["sample"] = img
                yield out
    

def mean_flat(tensor):
    return tensor.mean(dim=list(range(1, len(tensor.shape))))
def create_gaussian_diffusion(steps=2000):
    betas = get_named_beta_schedule(steps)
    return MyDiffusion(num_timesteps = steps, betas = betas)

class UniformSampler():
    def __init__(self, num_timesteps=2000):
        self._weights = np.ones([num_timesteps])
    def weights(self):
        return self._weights
    def sample(self, batch_size):
        w = self.weights()
        p = w / np.sum(w)
        indices_np = np.random.choice(len(p), size=(batch_size,), p=p)
        indices = th.from_numpy(indices_np).long().cuda()
        weights_np = 1 / (len(p) * p[indices_np])
        weights = th.from_numpy(weights_np).float().cuda()
        return indices, weights


vocab_dict = {
    'START': 0,
    'END': 1,
    'PAD': 2,
    'm': 3,  
    'a': 4,       
    'f': 5,        
    's': 6,     
    'e': 7,        
    'd': 8,    
    'v': 9,       
    'l': 10,     
    'k': 11,      
    'y': 12,    
    'r': 13,     
    'p': 14,    
    'n': 15,    
    'w': 16,    
    'q': 17,    
    'c': 18,    
    'g': 19,    
    'i': 20,     
    'h': 21,   
    't': 22,  
}
class_dict = {
                'antibacterial': 0,
                'anticancer': 1,
                'antifungal': 2,
                'antihypertensive': 3,
                'antiviral': 4,
                'cytotoxic': 5,
                'Hemolytic': 6,
                'unactivate': 7,
            }
generate_dict = {}
for k,v in vocab_dict.items():
    generate_dict[v] = k
def get_weights(model):      
    model.weight.requires_grad = False
    return model
class Generate():
    def __init__(self,steps,cond,model_path,batch_size,num_times):
        self.steps = steps
        self.num_steps = torch.tensor(steps).unsqueeze(0).cuda()
        self.class_name = torch.tensor(cond).unsqueeze(0).cuda()
        model = DModel()
        model.eval()
        model.load_state_dict(torch.load(model_path,),)
        self.model = model.cuda()
        self.diffusion = create_gaussian_diffusion(steps)
        self.batch_size = batch_size
        self.num_times = num_times
    def _scale_timesteps(self, t):
        return t.float() * (1000.0 / self.num_steps)
    def run_generate(self):
        model = self.model
        model_embs = torch.nn.Embedding(23,8,padding_idx=2)
        model_embs.weight = torch.nn.Parameter(model.word_embedding.weight.clone().cpu())
        model_embs = model_embs.cuda()
        model3 = get_weights(model_embs)
        loop_func_ = self.diffusion.p_sample_loop_progressive_infill
        sample_shape = (self.batch_size,32,8)
        all_seq = []
        all_dat = []
        for _ in range(self.num_times):
            run_out = self.generate(model,sample_shape,loop_func_,model3)
            all_seq.extend(run_out[0])
            all_dat.extend(run_out[1])
        return all_seq, all_dat
    def run_generate_noref(self):
        model = self.model
        model_embs = torch.nn.Embedding(23,8,padding_idx=2)
        model_embs.weight = torch.nn.Parameter(model.word_embedding.weight.clone().cpu())
        model_embs = model_embs.cuda()
        model3 = get_weights(model_embs)
        loop_func_ = self.diffusion.p_sample_loop_progressive_infill
        sample_shape = (self.batch_size,32,8)
        all_seq = []
        all_dat = []
        for _ in range(self.num_times):
            run_out = self.generate_noref(model,sample_shape,loop_func_,model3)
            all_seq.extend(run_out[0])
            all_dat.extend(run_out[1])
        return all_seq, all_dat
    def generate_noref(self,model,sample_shape,loop_func_,model3):
        from tqdm import tqdm
        loop_func_ = tqdm(
            loop_func_(
                        model,
                        sample_shape,
                        denoised_fn=partial(denoised_fn_round,model3.cuda()),
                        cond = None
                        ),            
            )
        for sample in loop_func_:
            final = sample["sample"]
        sample = final
        seq = self.model.get_logits(sample)
        ret = seq.detach().cpu().numpy()
        res = torch.argmax(seq,dim=2).cpu().tolist()
        res = [[generate_dict[i] for i in res[j]] for j in range(self.batch_size)]
        return res,ret

    def generate(self,model,sample_shape,loop_func_,model3):
        from tqdm import tqdm
        loop_func_ = tqdm(
            loop_func_(
                        model,
                        sample_shape,
                        denoised_fn=partial(denoised_fn_round,model3.cuda()),
                        cond = self.class_name
                        ),            
            )
        for sample in loop_func_:
            final = sample["sample"]
        sample = final
        seq = self.model.get_logits(sample)
        ret = seq.detach().cpu().numpy()
        res = torch.argmax(seq,dim=2).cpu().tolist()
        res = [[generate_dict[i] for i in res[j]] for j in range(self.batch_size)]
        return res,ret

def creat_key_generate():
    return {
        "steps": 2000,
        "cond": 2,
        "model_path": f"./model/model_0.0001_2000/best_model.pth",
        "num_times": 40,
        "num_per_run": 128,
        "out_path": f"./out"
    }


def run_generate(key):
    generate = Generate(
        steps=key["steps"],
        cond=key["cond"],
        model_path=key["model_path"],
        batch_size=key["num_per_run"],
        num_times=key["num_times"],
    )
    return generate.run_generate()
def run_generate_noref(key):
    generate = Generate(
        steps=key["steps"],
        cond=key["cond"],
        model_path=key["model_path"],
        batch_size=key["num_per_run"],
        num_times=key["num_times"],
    )
    return generate.run_generate_noref()

