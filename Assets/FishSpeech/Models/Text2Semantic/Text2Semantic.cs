using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using Unity.InferenceEngine;
using UnityEngine;
using DeviceType = Unity.InferenceEngine.DeviceType;

public class Text2Semantic
{
    public const int CodebooksNum = FishSpeech.CodebooksNum;
    public const int MaxSeqLen = FishSpeech.MaxSeqLen;

    private readonly Llama _llama;
    private readonly Embeddings _embeddings;

    private FishTokenizer _tokenizer;

    public Text2Semantic(Llama llama, Embeddings embeddings)
    {
        _llama = llama;
        _embeddings = embeddings;
    }

    public void Initialize(FishTokenizer tokenizer)
    {
        _tokenizer = tokenizer;
    }

    public async Task<Tensor<int>> Generate(
        Tensor<int> prompt,
        int maxNewTokens,
        float temperature,
        float topP,
        float repetitionPenalty)
    {
        int promptLength = prompt.shape[1];

        // Adjust max_new_tokens if needed
        if (maxNewTokens > 0 && promptLength + maxNewTokens > MaxSeqLen)
        {
            maxNewTokens = MaxSeqLen - promptLength;
            Debug.Log($"Truncating max_new_tokens to {maxNewTokens}");
        }
        else if (maxNewTokens == 0)
        {
            maxNewTokens = MaxSeqLen - promptLength;
        }

        int codebookDim = CodebooksNum + 1;
        var seq = new Tensor<int>(new TensorShape(codebookDim, MaxSeqLen));

        seq = seq.SetRange(prompt, .., ..promptLength);
        using var inputPos = new Tensor<int>(new TensorShape(promptLength), Enumerable.Range(0, promptLength).ToArray());
        var nextToken = await DecodeOneToken(prompt.View(1, codebookDim, -1), inputPos, temperature, topP, repetitionPenalty);

        seq = seq.SetRange(nextToken, .., promptLength);

        var nextTokens = await DecodeNTokens(nextToken.View(1, codebookDim, -1), promptLength, maxNewTokens - 1, temperature, topP, repetitionPenalty);

        seq = seq.Slice(.., ..(promptLength + 1 + nextTokens.shape[1]));
        seq = seq.SetRange(nextTokens, .., (promptLength + 1)..);

        return seq;
    }

    private async Task<Tensor<int>> DecodeNTokens(
        Tensor<int> curToken,
        int inputPos,
        int newTokensNum,
        float temperature,
        float topP,
        float repetitionPenalty)
    {
        // Initialize previous_tokens: shape (num_codebooks + 1, max_seq_len)
        var previousTokens = new Tensor<int>(new TensorShape(CodebooksNum + 1, MaxSeqLen), clearOnInit: true);

        for (int i = 0; i < newTokensNum; i++)
        {
            // Compute window
            int winSize = 16;
            Tensor<int> window;
            if (i < winSize)
            {
                window = previousTokens.Slice(.., ..winSize);
            }
            else
            {
                window = previousTokens.Slice(.., (i - winSize)..i);
            }

            using var inputPosTensor = new Tensor<int>(new TensorShape(1), new[] { inputPos });

            // Call DecodeOneTokenAR
            var nextToken = await DecodeOneToken(
                curToken,
                inputPosTensor,
                temperature,
                topP,
                repetitionPenalty,
                previousTokens: window
            );

            // Update input_pos
            inputPos++;

            // Update cur_token: shape (1, num_codebooks + 1, 1)
            curToken = nextToken.View(1, CodebooksNum + 1, 1);

            // Update previous_tokens: previous_tokens[:, i:i+1] = next_token
            previousTokens = previousTokens.Transform(nextToken, (prev, next) =>
            {
                prev[.., i] = next;

                return prev;
            });

            // Check for end token
            var imEndTokenId = _tokenizer.GetTokenId(FishTokenizer.IM_END_TOKEN);
            if (curToken[0, 0, -1] == imEndTokenId)
            {
                newTokensNum = i + 1;
                break;
            }

            window.Dispose();
            nextToken.Dispose();
        }

        // Return previous_tokens[:, :i+1]
        return previousTokens.Slice(.., ..newTokensNum);
    }

    private async Task<Tensor<int>> DecodeOneToken(Tensor<int> prompt, Tensor<int> inputPos,
        float temperature, float topP, float repetitionPenalty, Tensor<int> previousTokens = null)
    {
        (var tokenLogits, var hiddenStates) = await _llama.Generate(prompt, inputPos);

        var codebooks = new List<int>() {
            await Sample(
                tokenLogits,
                previousTokens?.Slice(0, ..),
                temperature,
                topP,
                repetitionPenalty
            )
        };

        _llama.CleanUpCache();

        using var _ = await _llama.GenerateFast(hiddenStates, 0);

        tokenLogits.Dispose();
        hiddenStates.Dispose();

        var newToken = codebooks[0] - _tokenizer.SemanticBeginId;
        if (newToken < 0)
            newToken = 0;

        codebooks.Add(newToken);

        for (int codebookIndex = 1; codebookIndex < CodebooksNum; codebookIndex++)
        {
            hiddenStates = await _embeddings.Generate(newToken);
            using var logits = await _llama.GenerateFast(hiddenStates, codebookIndex);
            using var prevToken = previousTokens?.Slice(codebookIndex + 1, ..);
            newToken = await Sample(logits, prevToken, temperature, topP, repetitionPenalty);

            codebooks.Add(newToken);

            hiddenStates.Dispose();
        }

        return new Tensor<int>(new TensorShape(codebooks.Count), codebooks.ToArray());
    }

    private async Task<int> Sample(Tensor<float> tokenLogits, Tensor<int> previousTokens, float temperature, float topP, float repetitionPenalty)
    {
        // Define shapes
        var logitsShape = tokenLogits.shape; // Shape: (batch, seq, vocab)
        var previousTokensShape = previousTokens != null ? previousTokens.shape : new TensorShape(0);

        var model = CreateSamplingModel(logitsShape, previousTokensShape, temperature, topP, repetitionPenalty);

        using var worker = new Worker(model, DeviceType.CPU);
        using var temperatureTensor = new Tensor<float>(new TensorShape(1), new[] { temperature });
        using var topPTensor = new Tensor<float>(new TensorShape(1), new[] { topP });
        using var repetitionPenaltyTensor = new Tensor<float>(new TensorShape(1), new[] { repetitionPenalty });

        // Set inputs
        worker.SetInput("logits", tokenLogits);
        if (previousTokens != null) worker.SetInput("previous_tokens", previousTokens);
        worker.SetInput("temperature", temperatureTensor);
        worker.SetInput("top_p", topPTensor);
        worker.SetInput("repetition_penalty", repetitionPenaltyTensor);

        worker.Schedule();

        var result = await worker.GetOutputAsArray<int>("sampled_index");
        return result[0];
    }

    private Model CreateSamplingModel(TensorShape logitsShape, TensorShape previousTokensShape, float temperature = 1.0f, float topP = 1.0f, float repetitionPenalty = 1.0f)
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