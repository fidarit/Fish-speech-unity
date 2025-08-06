using System;
using System.Threading.Tasks;
using Unity.InferenceEngine;

public class Llama : IDisposable
{
    private readonly BackendType _backend;

    private readonly Worker _mainWorker;
    private readonly Worker _fastWorker;


    public Llama(ModelAsset mainModel, ModelAsset fastModel, BackendType backend)
    {
        _mainWorker = new Worker(ModelLoader.Load(mainModel), _backend);
        _fastWorker = new Worker(ModelLoader.Load(fastModel), _backend);

        _backend = backend;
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
        Tensor<int> inputPos)
    {
        _fastWorker.SetInput("x", x);
        _fastWorker.SetInput("input_pos", inputPos);

        await _fastWorker.ScheduleAsync();

        return await _fastWorker.GetOutput<float>("codebook_logits");
    }

    public void CleanUpCache()
    {
        // TODO
    }
}