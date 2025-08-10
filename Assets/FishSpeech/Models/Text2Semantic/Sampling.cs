using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using Unity.InferenceEngine;

internal class Sampling : IDisposable
{
    private readonly Tensor _temperature;
    private readonly Tensor _topP;
    private readonly Tensor _repetitionPenalty;
    private readonly DeviceType _device;

    private readonly Dictionary<(TensorShape logitsShape, TensorShape previousTokensShape), Worker> _workers = new();

    public Sampling(float temperature, float topP, float repetitionPenalty, DeviceType device)
    {
        _topP = new Tensor<float>(new TensorShape(1), new[] { topP });
        _temperature = new Tensor<float>(new TensorShape(1), new[] { temperature });
        _repetitionPenalty = new Tensor<float>(new TensorShape(1), new[] { repetitionPenalty });
        _device = device;
    }

    public void Dispose()
    {
        _topP.Dispose();
        _temperature.Dispose();
        _repetitionPenalty.Dispose();

        foreach (var worker in _workers.Values)
            worker.Dispose();

        _workers.Clear();
    }


    public async Task<int> Sample(Tensor<float> tokenLogits, Tensor<int> previousTokens)
    {
        // Define shapes
        var logitsShape = tokenLogits.shape; // Shape: (batch, seq, vocab)
        var previousTokensShape = previousTokens != null ? previousTokens.shape : new TensorShape(0);

        var worker = GetWorker(logitsShape, previousTokensShape);

        // Set inputs
        worker.SetInput("logits", tokenLogits);
        if (previousTokens != null) worker.SetInput("previous_tokens", previousTokens);

        worker.Schedule();

        var result = await worker.GetOutputAsArray<int>("sampled_index");
        return result[0];
    }

    private Worker GetWorker(TensorShape logitsShape, TensorShape previousTokensShape)
    {
        var key = (logitsShape, previousTokensShape);
        if (_workers.TryGetValue(key, out var worker))
            return worker;
        else
        {
            var model = CreateSamplingModel(logitsShape, previousTokensShape);
            worker = new(model, _device);

            worker.SetInput("temperature", _temperature);
            worker.SetInput("top_p", _topP);
            worker.SetInput("repetition_penalty", _repetitionPenalty);

            return _workers[key] = worker;
        }
    }

    private Model CreateSamplingModel(TensorShape logitsShape, TensorShape previousTokensShape)
    {
        // Create functional graph
        var graph = new FunctionalGraph();

        // Add inputs: logits (batch, seq, vocab), previous_tokens (batch, seq), scalars for temperature, top_p, repetition_penalty
        var logits = graph.AddInput<float>(logitsShape, "logits");
        var tempTensor = graph.AddInput<float>(new TensorShape(1), "temperature");
        var topPTensor = graph.AddInput<float>(new TensorShape(1), "top_p");
        var repPenaltyTensor = graph.AddInput<float>(new TensorShape(1), "repetition_penalty");

        // Select last token's logits: logits[0, -1]
        var lastLogits = logits[0, ^1]; // Shape: (vocab)

        // Apply repetition penalty if previous_tokens is provided
        var modifiedLogits = lastLogits;
        if (previousTokensShape.length > 0)
        {
            var previousTokens = graph.AddInput<int>(previousTokensShape, "previous_tokens");

            // Gather scores for previous tokens
            var scores = lastLogits.Gather(dim: 0, previousTokens);

            // Apply penalty: score < 0 ? score * penalty : score / penalty
            var penaltyApplied = Functional.Where(
                scores < 0,
                scores * repPenaltyTensor,
                scores / repPenaltyTensor
            );

            // Scatter modified scores back into logits
            modifiedLogits = Functional.Scatter(lastLogits, dim: 0, previousTokens, penaltyApplied);
        }

        // Approximate top-p sampling without Sort/SortIndices
        var probs = Functional.Softmax(modifiedLogits, dim: -1);
        var cumProbs = Functional.CumSum(probs, dim: -1);

        // Mask logits where cumProbs > top_p, keep at least one
        var indicesToRemove = cumProbs > topPTensor;
        indicesToRemove[0] = Functional.Constant(0f); // Keep first element
        modifiedLogits = Functional.Where(indicesToRemove, Functional.Constant(-float.MaxValue), modifiedLogits);

        // Apply temperature (replace Maximum with conditional to avoid division by near-zero)
        var safeTemp = Functional.Where(tempTensor < 1e-5f, Functional.Constant(1e-5f), tempTensor);
        modifiedLogits = modifiedLogits / safeTemp;

        // Compute softmax probabilities
        probs = Functional.Softmax(modifiedLogits, dim: -1);

        // Approximate Gumbel-Max trick
        var random = Functional.Rand(new[] { logitsShape[2] });
        var q = -Functional.Log(random + 1e-10f); // Add small epsilon to avoid log(0)
        var gumbelProbs = probs / q;

        // Sample index
        var sampledIndex = Functional.ArgMax(gumbelProbs, dim: -1, keepdim: true);
        sampledIndex = sampledIndex.Int();

        // Add output
        graph.AddOutput(sampledIndex, "sampled_index");

        // Compile model
        return graph.Compile();
    }
}