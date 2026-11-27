import math
import torch
from torch import nn, optim
import torch.nn.functional as F
from tqdm import tqdm
from diffusion.structure_refinement.decoder import GemNetTDecoder
from diffusion.structure_refinement.cspnet import CSPNet
from diffusion.structure_refinement.diff_utils import BetaScheduler, SigmaScheduler
from diffusion.structure_refinement.diff_utils import d_log_p_wrapped_normal
from diffusion.structure_refinement.data_utils import lattice_params_to_matrix_torch
MAX_ATOMIC_NUM=100

# ============================================================
# 初学者阅读导览：CSPDiffusion 在 Step 2 和 Step 3 中分别做什么
# ============================================================
# Step 2 训练时：
#   diff_train.py -> train_epoch -> model(batch) -> CSPDiffusion.forward(batch)
#   真实坐标/晶格被随机加噪，CSPNet 学习预测“加进去的噪声/score”。
#   损失由两部分组成：
#     loss_lattice：预测晶格噪声 pred_l 与真实随机噪声 rand_l 的 MSE；
#     loss_coord：预测坐标 score pred_x 与 wrapped normal 目标 tar_x 的 MSE。
#
# Step 3 采样时：
#   crysllmgen_sample.py -> diffusion_model.sample(batch, diff_steps)
#   batch 中的 atom_types 来自 LLM 生成并解析后的晶体骨架；
#   sample() 从 LLM 给出的初始 frac_coords/lattice 出发，执行从 t=diff_steps 到 0
#   的 predictor-corrector 反向扩散，输出细化后的 frac_coords 和 lattices。
#
# 关键点：本文件不会让 diffusion 重新生成元素种类。atom_types 是 decoder 输入条件，
# 输出只包含 lattice_out 与 coord_out，因此它对应论文里“固定离散原子类型，细化连续几何”。


### Model definition

class SinusoidalTimeEmbeddings(nn.Module):
    """ Attention is all you need. """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    # 功能与数据流：把整数扩散时间步 time 转为连续 sin/cos 向量；输入 shape=(batch_size,)，
    # 输出 shape=(batch_size, dim)，供 CSPNet 感知当前噪声强度。
    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


# 功能与数据流：封装完整 diffusion 模型；输入 timesteps/run_type，内部创建 CSPNet 噪声预测器、
# beta/sigma 噪声日程、Adam 优化器和学习率调度器，供 Step 2 训练和 Step 3 采样共用。
class CSPDiffusion(nn.Module):
    def __init__(self,timesteps, run_type) -> None:
        super(CSPDiffusion, self).__init__()
        self.decoder =CSPNet(hidden_dim = 512,max_atoms = 100,
                             num_layers = 6, act_fn = 'silu', dis_emb = 'sin',
                              num_freqs = 128, edge_style = 'fc',max_neighbors= 20,
                             cutoff = 7, run_type = run_type, ln = True, ip = True, smooth = False,pred_type = False)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.beta_scheduler = BetaScheduler(timesteps=timesteps,scheduler_mode = 'cosine')
        self.sigma_scheduler = SigmaScheduler(timesteps=timesteps,sigma_begin = 0.005, sigma_end = 0.5)
        self.time_dim = 256
        self.time_embedding = SinusoidalTimeEmbeddings(self.time_dim)
        self.keep_lattice = False
        self.keep_coords = False
        self.optim = optim.Adam(self.parameters(), lr=0.001)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optim, mode='min', factor=0.6, patience=30, threshold=0.0001)

    # [S2-7] 功能与数据流：训练前向传播；输入 PyG Batch 中的干净 lengths/angles/frac_coords/
    # atom_types，随机采样时间步并加噪，CSPNet 预测晶格噪声 pred_l 和坐标 score pred_x，
    # 输出总损失、晶格损失、坐标损失，供 diff_train.py 反向传播。
    def forward(self, batch):

        batch_size = batch.num_graphs
        times = self.beta_scheduler.uniform_sample_t(batch_size, self.device)
        time_emb = self.time_embedding(times)

        alphas_cumprod = self.beta_scheduler.alphas_cumprod[times]

        c0 = torch.sqrt(alphas_cumprod)
        c1 = torch.sqrt(1. - alphas_cumprod)

        sigmas = self.sigma_scheduler.sigmas[times]
        sigmas_norm = self.sigma_scheduler.sigmas_norm[times]

        lattices = lattice_params_to_matrix_torch(batch.lengths, batch.angles)
        frac_coords = batch.frac_coords

        rand_l, rand_x = torch.randn_like(lattices), torch.randn_like(frac_coords)

        input_lattice = c0[:, None, None] * lattices + c1[:, None, None] * rand_l
        sigmas_per_atom = sigmas.repeat_interleave(batch.num_atoms)[:, None]
        sigmas_norm_per_atom = sigmas_norm.repeat_interleave(batch.num_atoms)[:, None]
        input_frac_coords = (frac_coords + sigmas_per_atom * rand_x) % 1.

        if self.keep_coords:
            input_frac_coords = frac_coords

        if self.keep_lattice:
            input_lattice = lattices

        pred_l, pred_x = self.decoder(time_emb, batch.atom_types, input_frac_coords, input_lattice, batch.num_atoms, batch.batch)
        # pred_l, pred_x = self.decoder(time_emb, batch.atom_types, input_frac_coords, input_lattice, batch)
        tar_x = d_log_p_wrapped_normal(sigmas_per_atom * rand_x, sigmas_per_atom) / torch.sqrt(sigmas_norm_per_atom)

        loss_lattice = F.mse_loss(pred_l, rand_l)
        loss_coord = F.mse_loss(pred_x, tar_x)

        loss = loss_lattice +loss_coord

        return loss, loss_lattice, loss_coord

    # [S3-7] 功能与数据流：采样/细化入口；输入来自 LLM 骨架的 PyG Batch，以固定 atom_types
    # 为条件，从初始 frac_coords/lattices 出发做 diff_steps 到 0 的反向扩散，输出最终结构和轨迹。
    @torch.no_grad()
    def sample(self, batch, step_lr = 1e-5,diff_steps = 1000):
        batch_size = batch.num_graphs

        # CrysLLMGen
        x_T= batch.frac_coords
        l_T = lattice_params_to_matrix_torch(batch.lengths, batch.angles)

        # CSP Task
        # l_T, x_T = torch.randn([batch_size, 3, 3]).to(self.device), torch.rand([batch.num_nodes, 3]).to(self.device)

        if self.keep_coords:
            x_T = batch.frac_coords

        if self.keep_lattice:
            l_T = lattice_params_to_matrix_torch(batch.lengths, batch.angles)

        # time_start = self.beta_scheduler.timesteps
        time_start = diff_steps

        traj = {time_start : {
            'num_atoms' : batch.num_atoms,
            'atom_types' : batch.atom_types,
            'frac_coords' : x_T % 1.,
            'lattices' : l_T
        }}


        for t in tqdm(range(time_start, 0, -1)):

            times = torch.full((batch_size, ), t, device = self.device)

            time_emb = self.time_embedding(times)
            
            alphas = self.beta_scheduler.alphas[t]
            alphas_cumprod = self.beta_scheduler.alphas_cumprod[t]

            sigmas = self.beta_scheduler.sigmas[t]
            sigma_x = self.sigma_scheduler.sigmas[t]
            sigma_norm = self.sigma_scheduler.sigmas_norm[t]


            c0 = 1.0 / torch.sqrt(alphas)
            c1 = (1 - alphas) / torch.sqrt(1 - alphas_cumprod)

            x_t = traj[t]['frac_coords']
            l_t = traj[t]['lattices']

            if self.keep_coords:
                x_t = x_T

            if self.keep_lattice:
                l_t = l_T

            # PC-sampling refers to "Score-Based Generative Modeling through Stochastic Differential Equations"
            # Origin code : https://github.com/yang-song/score_sde/blob/main/sampling.py

            # Corrector
            rand_x = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)

            step_size = step_lr * (sigma_x / self.sigma_scheduler.sigma_begin) ** 2
            std_x = torch.sqrt(2 * step_size)

            pred_l, pred_x = self.decoder(time_emb, batch.atom_types, x_t, l_t, batch.num_atoms, batch.batch)

            pred_x = pred_x * torch.sqrt(sigma_norm)

            x_t_minus_05 = x_t - step_size * pred_x + std_x * rand_x if not self.keep_coords else x_t

            l_t_minus_05 = l_t if not self.keep_lattice else l_t

            # Predictor
            rand_l = torch.randn_like(l_T) if t > 1 else torch.zeros_like(l_T)
            rand_x = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)

            adjacent_sigma_x = self.sigma_scheduler.sigmas[t-1] 
            step_size = (sigma_x ** 2 - adjacent_sigma_x ** 2)
            std_x = torch.sqrt((adjacent_sigma_x ** 2 * (sigma_x ** 2 - adjacent_sigma_x ** 2)) / (sigma_x ** 2))   

            pred_l, pred_x = self.decoder(time_emb, batch.atom_types, x_t_minus_05, l_t_minus_05, batch.num_atoms, batch.batch)

            pred_x = pred_x * torch.sqrt(sigma_norm)

            x_t_minus_1 = x_t_minus_05 - step_size * pred_x + std_x * rand_x if not self.keep_coords else x_t

            l_t_minus_1 = c0 * (l_t_minus_05 - c1 * pred_l) + sigmas * rand_l if not self.keep_lattice else l_t


            traj[t - 1] = {
                'num_atoms' : batch.num_atoms,
                'atom_types' : batch.atom_types,
                'frac_coords' : x_t_minus_1 % 1.,
                'lattices' : l_t_minus_1              
            }

        traj_stack = {
            'num_atoms' : batch.num_atoms,
            'atom_types' : batch.atom_types,
            'all_frac_coords' : torch.stack([traj[i]['frac_coords'] for i in range(time_start, -1, -1)]),
            'all_lattices' : torch.stack([traj[i]['lattices'] for i in range(time_start, -1, -1)])
        }

        return traj[0], traj_stack

    
