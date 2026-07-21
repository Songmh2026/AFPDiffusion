import time
import torch
import numpy as np
from src.model import DModel
from torch.optim import AdamW
from torch.utils.data import random_split,Dataset,DataLoader
from src.diffusion import create_gaussian_diffusion, UniformSampler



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

class MyDataset(Dataset):
    def __init__(self,file_path = "./data/all_run"):
        with open(file_path) as rf:
            self.lines = rf.readlines()

    def __len__(self):
        return len(self.lines)

    def __getitem__(self, item):
        line_list = self.lines[item].split()
        acid = line_list[0].lower()
        cond = int(line_list[1].strip())
        word_lst = [x for x in acid]
        tokenized = [0]+[vocab_dict.get(x) for x in word_lst]+[1]
        len_tok = len(tokenized)
        if len_tok < 32:
            for i in range(32-len_tok):
                tokenized = tokenized + [2]
        assert len(tokenized) == 32
        assert cond in [0,1]
        return np.array(tokenized),cond


def train(key,pretrain_model = None):
    from tqdm import tqdm
    device = torch.device("cuda:0")
    model = DModel()
    if pretrain_model != None:
        print("load pretrain model!")
        model.load_state_dict(torch.load(pretrain_model,),)
    diffusion = create_gaussian_diffusion(key["num_timesteps"])
    sampler = UniformSampler(key["num_timesteps"])
    model.cuda()
    data = MyDataset()
    length = len(data)
    train_size, validate_size = int(0.9 * length), length - int(0.9 * length)
    train_data, test_data = random_split(data,[train_size,validate_size])
    train_loader = DataLoader(train_data,batch_size=key["batch_size"],shuffle=True,num_workers=key["num_workers"],pin_memory=True)
    test_loader = DataLoader(test_data,batch_size=int(key["batch_size"]/4),shuffle=True,num_workers=key["num_workers"],pin_memory=True)
    opt = AdamW(model.parameters(),lr = key["lr"] )
    best_loss = 100
    for epoch in range(key["epoch"]):
        train_loss = 0
        tem_num = 0
        start_time = time.time()
        model.train(True)
        for i,data in enumerate(train_loader):
            seq,cond = data
            seq = seq.cuda()
            cond = cond.cuda()
            opt.zero_grad()
            time_steps, weights = sampler.sample(batch_size=seq.shape[0])
            time_steps = time_steps.cuda()
            loss = diffusion.cal_loss(model,seq,time_steps,cond).mean()
            loss.backward()
            opt.step()
            train_loss += loss.item()
            tem_num += 1
        train_loss = train_loss/tem_num

        model.train(False)
        test_loss = 0
        tem_num = 0
        for i, vdata in enumerate(test_loader):
            seq, cond = vdata
            seq = seq.cuda()
            cond = cond.cuda()
            time_steps, weights = sampler.sample(batch_size=seq.shape[0])
            time_steps = time_steps.cuda()
            loss = diffusion.cal_loss(model,seq,time_steps,cond).mean()
            test_loss += loss.item()
            tem_num += 1
        test_loss = test_loss/tem_num
        if test_loss < best_loss:
            best_loss = test_loss
            torch.save(model.state_dict(),f"{key['model_path']}/best_model.pth")
            if epoch > 5000:
                torch.save(model.state_dict(), f"{key['model_path']}/best_model_{epoch}_{train_loss}_{test_loss}.pth")
        if epoch % 10 == 0:
            torch.save(model.state_dict(),f"{key['model_path']}/model_{epoch}_{train_loss}_{test_loss}.pth")
        print(f"Epoch {epoch}, Train loss : {train_loss}, Test loss : {test_loss}")
        print(f"Run time : {time.time()-start_time} s")


def creat_key():
    return {
        "lr"            : 0.001,
        "epoch"         : 20000,
        "log_path"      : "./train.log",
        "batch_size"    : 512,
        "num_workers"   : 10,
        "model_path"    : "./model",
        "num_timesteps" : 100,
    }


def run(key = None,pretrain_model = None):
    if key == None:
        key = creat_key()
    import os
    if not os.path.exists(key["model_path"]):
        os.mkdir(key["model_path"])
    train(key,pretrain_model)

class MyDataset_nocond(Dataset):
    def __init__(self,file_path = "./data/uniprot_row.seq"):
        with open(file_path) as rf:
            self.lines = rf.readlines()
    def __len__(self):
        return len(self.lines)
    def __getitem__(self, item):
        acid = self.lines[item].strip().lower()
        word_lst = [x for x in acid]
        tokenized = [0]+[vocab_dict.get(x) for x in word_lst]+[1]
        len_tok = len(tokenized)
        if len_tok < 32:
            for i in range(32-len_tok):
                tokenized = tokenized + [2]
        assert len(tokenized) == 32
        return np.array(tokenized)
    
def train_nocond(key):
    from tqdm import tqdm
    device = torch.device("cuda:0")
    model = DModel()
    diffusion = create_gaussian_diffusion(key["num_timesteps"])
    sampler = UniformSampler(key["num_timesteps"])
    model.cuda()
    data = MyDataset_nocond()
    length = len(data)
    train_size, validate_size = int(0.9 * length), length - int(0.9 * length)
    train_data, test_data = random_split(data,[train_size,validate_size])
    train_loader = DataLoader(train_data,batch_size=key["batch_size"],shuffle=True,num_workers=key["num_workers"])
    test_loader = DataLoader(test_data,batch_size=int(key["batch_size"]/4),shuffle=True,num_workers=key["num_workers"])
    opt = AdamW(model.parameters(),lr = key["lr"] )

    best_loss = 100
    for epoch in range(key["epoch"]):
        train_loss = 0
        tem_num = 0
        start_time = time.time()
        model.train(True)
        for i,data in enumerate(tqdm(train_loader)):
            seq = data
            seq = seq.cuda()
            opt.zero_grad()
            time_steps, weights = sampler.sample(batch_size=seq.shape[0])
            time_steps = time_steps.cuda()
            loss = diffusion.cal_loss(model,seq,time_steps).mean()
            loss.backward()
            opt.step()
            train_loss += loss.item()
            tem_num += 1
        train_loss = train_loss/tem_num
        model.train(False)
        test_loss = 0
        tem_num = 0
        for i, vdata in enumerate(test_loader):
            seq = vdata
            seq = seq.cuda()
            time_steps, weights = sampler.sample(batch_size=seq.shape[0])
            time_steps = time_steps.cuda()
            loss = diffusion.cal_loss(model,seq,time_steps).mean()
            test_loss += loss.item()
            tem_num += 1
        test_loss = test_loss/tem_num
        if test_loss < best_loss:
            best_loss = test_loss
            torch.save(model.state_dict(),f"{key['model_path']}/best_model.pth")
            if epoch > 5000:
                torch.save(model.state_dict(), f"{key['model_path']}/best_model_{epoch}_{train_loss}_{test_loss}.pth")
        if epoch % 10 == 0:
            torch.save(model.state_dict(),f"{key['model_path']}/model_{epoch}_{train_loss}_{test_loss}.pth")
        print(f"Epoch {epoch}, Train loss : {train_loss}, Test loss : {test_loss}")
        print(f"Run time : {time.time()-start_time} s")
def run_nocond(key = None):
    if key == None:
        key = creat_key()
    import os
    if not os.path.exists(key["model_path"]):
        os.mkdir(key["model_path"])
    train_nocond(key)