"""Save complete CPU SAC branch points and verify numerical training state."""
from io import BytesIO
from pathlib import Path
import random
from zipfile import ZipFile

import numpy as np
import torch
from stable_baselines3 import SAC

from .records import read_json, write_json
from .warm_start import file_hash


def capture_rng(action_space):
    algo, values, pos, has, cache = np.random.get_state()
    return {"python":random.getstate(), "numpy":[algo,values.tolist(),pos,has,cache],
            "torch_cpu":torch.get_rng_state().tolist(), "action_space":action_space.np_random.bit_generator.state}


def restore_rng(state, action_space):
    ver, values, gauss = state["python"]
    random.setstate((ver,tuple(values),gauss))
    algo, values, pos, has, cache = state["numpy"]
    np.random.set_state((algo,np.asarray(values,dtype=np.uint32),pos,has,cache))
    torch.set_rng_state(torch.tensor(state["torch_cpu"],dtype=torch.uint8))
    action_space.np_random.bit_generator.state = state["action_space"]


def equal_state(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys() == b.keys() and all(equal_state(v,b[k]) for k,v in a.items())
    if isinstance(a,(list,tuple)):
        return type(a) is type(b) and len(a)==len(b) and all(equal_state(x,y) for x,y in zip(a,b))
    if isinstance(a,torch.Tensor):
        return isinstance(b,torch.Tensor) and a.dtype == b.dtype and torch.equal(a,b)
    return a == b


def compare_archives(left,right):
    with ZipFile(left) as a, ZipFile(right) as b:
        files = {name for name in a.namelist() if name.endswith(".pth")}
        required = {"policy.pth","pytorch_variables.pth","actor.optimizer.pth","critic.optimizer.pth","ent_coef_optimizer.pth"}
        if files != required or files != {name for name in b.namelist() if name.endswith(".pth")}:
            raise ValueError("Unexpected SAC model or optimizer components.")
        def read(archive,name):
            return torch.load(BytesIO(archive.read(name)),map_location="cpu",weights_only=True)
        return {name:equal_state(read(a,name),read(b,name)) for name in sorted(files)}


def save_parent(model,folder):
    model.save(folder/"model.zip")
    model.save_replay_buffer(folder/"buffer.pkl")
    write_json(folder/"rng.json",capture_rng(model.action_space))
    info = dict(steps=model.num_timesteps, updates=model._n_updates, buffer_rows=model.replay_buffer.size(),
                buffer_pos=model.replay_buffer.pos, buffer_full=model.replay_buffer.full,
                hashes={name:file_hash(folder/name) for name in ("model.zip","buffer.pkl","rng.json")})
    write_json(folder/"snapshot.json",info)
    return info


def load_parent(folder,env):
    info=read_json(folder/"snapshot.json")
    if any(file_hash(folder/name)!=digest for name,digest in info["hashes"].items()):
        raise ValueError("Fork snapshot changed.")
    model=SAC.load(folder/"model.zip",env=env,force_reset=True,device="cpu")
    model.load_replay_buffer(folder/"buffer.pkl")
    buf=model.replay_buffer
    if (model.num_timesteps,model._n_updates,buf.size(),buf.pos,buf.full) != (
            info["steps"],info["updates"],info["buffer_rows"],info["buffer_pos"],info["buffer_full"]):
        raise ValueError("Fork optimizer counters or replay buffer differ.")
    if model.ent_coef_optimizer.param_groups[0]["params"][0] is not model.log_ent_coef:
        raise ValueError("Entropy optimizer disconnected from temperature.")
    restore_rng(read_json(folder/"rng.json"),model.action_space)
    return model
