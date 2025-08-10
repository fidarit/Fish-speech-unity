using System;
using System.Threading.Tasks;
using Unity.InferenceEngine;

public class Llama : IDisposable
{
    private readonly Worker _mainWorker;
    private readonly Worker _fastWorker;

    private Tensor _k_caches_fast;
    private Tensor _v_caches_fast;

    private TensorShape _fastModelCacheShape = new(4, 1, 2, 8, 64);

    public Llama(ModelAsset mainModelAsset, ModelAsset fastModelAsset, DeviceType device)
    {
        var mainModel = ModelLoader.Load(mainModelAsset);
        var fastModel = ModelLoader.Load(fastModelAsset);

        _mainWorker = new Worker(mainModel, device);
        _fastWorker = new Worker(fastModel, device);
    }

    public void Dispose()
    {
        _mainWorker.Dispose();
        _fastWorker.Dispose();
    }

    public async Task<(Tensor<float> tokenLogits, Tensor<float> hiddenStates)> Generate(
        Tensor<int> x,
        Tensor<int> inputPos)
    {
        _mainWorker.SetInput("x", x);
        _mainWorker.SetInput("input_pos", inputPos);

        await _mainWorker.ScheduleAsync();

        var tokenLogits = await _mainWorker.GetOutput<float>("token_logits");
        var hiddenStates = await _mainWorker.GetOutput<float>("hidden_states");

        return (tokenLogits, hiddenStates);
    }

    public async Task<Tensor<float>> GenerateFast(
        Tensor<float> x,
        int inputPos)
    {
        if (x.shape.rank > 2)
            x.Reshape(x.shape.Squeeze(0));
        
        if (x.shape.rank < 2)
            x.Reshape(x.shape.Unsqueeze(0));

        using var inputPosTensor = new Tensor<int>(new TensorShape(1), new[] { inputPos });

        _k_caches_fast ??= new Tensor<float>(_fastModelCacheShape);
        _v_caches_fast ??= new Tensor<float>(_fastModelCacheShape);

        _fastWorker.SetInput("x", x);
        _fastWorker.SetInput("input_pos", inputPosTensor);
        _fastWorker.SetInput("k_caches_in", _k_caches_fast);
        _fastWorker.SetInput("v_caches_in", _v_caches_fast);

        await _fastWorker.ScheduleAsync();

        _k_caches_fast.Dispose();
        _v_caches_fast.Dispose();

        _k_caches_fast = _fastWorker.PeekOutput("k_caches_out");
        _v_caches_fast = _fastWorker.PeekOutput("v_caches_out");

        return await _fastWorker.GetOutput<float>("codebook_logits");
    }

    public void CleanUpCache()
    {
        _k_caches_fast?.Dispose();
        _v_caches_fast?.Dispose();

        _k_caches_fast = null;
        _v_caches_fast = null;
    }
}