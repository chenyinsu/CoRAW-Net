from utils.registry import FORWARD_REGISTRY
from fvcore.nn import FlopCountAnalysis, flop_count_table
import torch


@FORWARD_REGISTRY.register(suffix='DNF')
def train_forward(config, model, data):
    raw = data['noisy_raw'].cuda(non_blocking=True)
    # print("//////////////////////////////////////////////////////")
    # print("==== Checking ratio and iso ====")
    # print("data keys:", data.keys())
    # print("ratio:", data.get('ratio', None))
    # print("iso:", data.get('iso', None))
    # assert data.get('ratio') is not None, "ratio is None!"
    # assert data.get('iso') is not None, "iso is None!"

    # 转成 Tensor
    ratio = torch.tensor([data['ratio']], device=raw.device).float()
    iso = torch.tensor([data['iso']], device=raw.device).float()

    raw_gt = data['clean_raw'].cuda(non_blocking=True)
    rgb_gt = data['clean_rgb'].cuda(non_blocking=True)

    rgb_out, raw_out = model(raw, ratio, iso)
    return {'rgb': rgb_out, 'raw': raw_out}, {'rgb': rgb_gt, 'raw': raw_gt}


@FORWARD_REGISTRY.register(suffix='DNF')
def test_forward(config, model, data):
    if not config['test'].get('cpu', False):
        raw = data['noisy_raw'].cuda(non_blocking=True)
        # 转成 Tensor
        ratio = torch.tensor([data['ratio']], device=raw.device).float()
        iso = torch.tensor([data['iso']], device=raw.device).float()
        raw_gt = data['clean_raw'].cuda(non_blocking=True)
        rgb_gt = data['clean_rgb'].cuda(non_blocking=True)
    else:
        raw = data['noisy_raw']
        # 转成 Tensor
        ratio = torch.tensor([data['ratio']], device=raw.device).float()
        iso = torch.tensor([data['iso']], device=raw.device).float()
        raw_gt = data['clean_raw']
        rgb_gt = data['clean_rgb']
    img_files = data['img_file']
    lbl_files = data['lbl_file']

    rgb_out, raw_out = model(raw, ratio, iso)

    ###### | output                          | label                         | img and label names
    return {'rgb': rgb_out, 'raw': raw_out}, {'rgb': rgb_gt, 'raw': raw_gt}, img_files, lbl_files


@FORWARD_REGISTRY.register(suffix='DNF')  # without label, for inference only
def inference(config, model, data):
    raw = data['noisy_raw'].cuda(non_blocking=True)
    img_files = data['img_file']

    rgb_out, raw_out = model(raw)

    ###### | output                          | img names
    return {'rgb': rgb_out, 'raw': raw_out}, img_files


@FORWARD_REGISTRY.register()
def DNF_profile(config, model, data, logger):
    x = data['noisy_raw'].cuda()
    flops = FlopCountAnalysis(model, x)
    logger.info('Detaild FLOPs:\n' + flop_count_table(flops))
    flops_total = flops.total()
    logger.info(f"Total FLOPs: {flops_total:,}")
