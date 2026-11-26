"""Validate that a real ACLGraph replay rewrites every output element."""


def check_replays(graph, outputs, reference, repeats):
    import torch

    for replay in range(repeats):
        for output in outputs:
            if output.numel():
                output.fill_(float('nan'))
        graph.replay()
        torch.npu.synchronize()
        for label, actual, expected in zip(('Attention', 'LSE'), outputs, reference):
            if not torch.equal(actual, expected):
                raise AssertionError(f'ACLGraph replay {replay + 1} {label} differs from eager')


def verify_fixed_outputs(call, replays=3):
    import torch

    reference = call()
    outputs = tuple(torch.empty_like(tensor) for tensor in reference)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    try:
        with torch.npu.graph(graph):
            call(out=outputs)
        check_replays(graph, outputs, reference, replays)
    finally:
        graph.reset()
    return outputs
