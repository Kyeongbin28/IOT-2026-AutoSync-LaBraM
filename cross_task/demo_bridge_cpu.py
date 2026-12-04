"""CPU tensor-shape demonstration only; synthetic input is not EEG evidence."""
from __future__ import annotations
import argparse


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size",type=int,default=1)
    args=parser.parse_args()
    if not 1<=args.batch_size<=4:parser.error("For this CPU demonstration, use batch size 1..4")
    import torch
    from temporal_block_replacement import TemporalResidualBridge
    from replacement_ablation_controls import PointwiseResidualBridge,PermutedTemporalResidualBridge,IdentityBlock
    torch.set_num_threads(4)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        x=torch.randn(args.batch_size,231,200,device="cpu")
        with torch.inference_mode():
            for cls in (IdentityBlock,PointwiseResidualBridge,TemporalResidualBridge,PermutedTemporalResidualBridge):
                model=cls().eval()
                y=model(x)
                print(cls.__name__,"shape",tuple(y.shape),"parameters",sum(p.numel() for p in model.parameters()),"device",y.device)
    print("Synthetic CPU shape demo only; not a trained model, dataset example, accuracy result or GPU benchmark.")


if __name__=="__main__":main()
