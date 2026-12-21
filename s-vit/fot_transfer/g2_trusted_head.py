"""Opt-in public diagnostic only. An independent local process sees exact head gradients."""
import torch
import torch.multiprocessing as mp

from training.secure import from_share, raw_share
from training.trusted import pack, split_q24, unpack


class HeadAdam:
    """Adam step without weight decay. No weights needed to compute the decrement."""
    def __init__(self, config):
        self.config = config
        self.step = 0
        self.m = self.v = None

    def decrement(self, grad):
        p = self.config
        if self.step == 0:
            self.m, self.v = torch.zeros_like(grad), torch.zeros_like(grad)
        self.step += 1
        self.m.lerp_(grad, 1-p.beta1)
        self.v.mul_(p.beta2).addcmul_(grad, grad, value=1-p.beta2)
        mh = self.m/(1-p.beta1**self.step)
        vh = self.v/(1-p.beta2**self.step)
        return p.lr*mh/(vh.sqrt()+p.epsilon)


def exchange(conn, head, grad):
    if grad._tensor.encoder.scale != 2**24 or head._tensor.encoder.scale != 2**24:
        raise ValueError('TTP requires Q24 shares')
    payload = pack(raw_share(grad))
    conn.send_bytes(payload)
    response = conn.recv_bytes(len(payload))
    decrement = from_share(unpack(response, head.shape).to(head.device), 24)
    return head-decrement, len(payload), len(response)


def _participant(rank, rendezvous, args, pipes):
    from .g2_mpc import CONFIG, worker
    torch.set_num_threads(1)
    if rank == 3:
        adam = HeadAdam(CONFIG)
        for client, _ in pipes:
            client.close()
        for _ in range(args.steps):
            shares = [unpack(server.recv_bytes(), (-1,)) for _, server in pipes]
            grad = sum(shares).double()/2**24
            if not torch.isfinite(grad).all() or grad.abs().max() > CONFIG.c_bound:
                raise ArithmeticError('TTP head gradient out of range')
            parts = split_q24(adam.decrement(grad))
            for (_, server), payload in zip(pipes, parts):
                server.send_bytes(payload)
        return
    for i, (client, server) in enumerate(pipes):
        server.close()
        if i != rank:
            client.close()
    worker(rank, rendezvous, args, pipes[rank][0])


def launch(rendezvous, args):
    if args.mode != 'fixture' and (args.mode != 'full' or args.dataset != 'tiny-imagenet'
                                  or args.batch_size != 4):
        raise ValueError('TTP diagnostic only supports fixture or four public Tiny-ImageNet images')
    ctx = mp.get_context('spawn')
    pipes = [ctx.Pipe() for _ in range(3)]
    try:
        mp.spawn(_participant, args=(rendezvous, args, pipes), nprocs=4, join=True)
    finally:
        for pair in pipes:
            for conn in pair:
                conn.close()
