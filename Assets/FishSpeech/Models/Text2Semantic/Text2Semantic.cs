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
    private readonly Sampling _sampling;

    private FishTokenizer _tokenizer;

    public Text2Semantic(Llama llama, Embeddings embeddings,
        float temperature, float topP, float repetitionPenalty)
    {
        _llama = llama;
        _embeddings = embeddings;
        _sampling = new(temperature, topP, repetitionPenalty, DeviceType.CPU);
    }

    public void Initialize(FishTokenizer tokenizer)
    {
        _tokenizer = tokenizer;
    }

    public async Task<Tensor<int>> Generate(
        Tensor<int> prompt,
        int maxNewTokens)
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
        prompt.View_(1, codebookDim, -1);
        using var inputPos = new Tensor<int>(new TensorShape(promptLength), Enumerable.Range(0, promptLength).ToArray());
        using var nextToken = await DecodeOneToken(prompt, inputPos);

        seq = seq.SetRange(nextToken, .., promptLength);

        nextToken.View_(1, codebookDim, -1);
        using var nextTokens = await DecodeNTokens(nextToken, promptLength, maxNewTokens - 1);

        seq = seq.Slice(.., ..(promptLength + 1 + nextTokens.shape[1]));
        seq = seq.SetRange(nextTokens, .., (promptLength + 1)..);

        return seq;
    }

    private async Task<Tensor<int>> DecodeNTokens(
        Tensor<int> curToken,
        int inputPos,
        int newTokensNum)
    {
        // Initialize previous_tokens: shape (num_codebooks + 1, max_seq_len)
        var previousTokens = new Tensor<int>(new TensorShape(CodebooksNum + 1, MaxSeqLen), clearOnInit: true);
        var imEndTokenId = _tokenizer.GetTokenId(FishTokenizer.IM_END_TOKEN);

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
                previousTokens: window
            );

            // Update input_pos
            inputPos++;

            // Update cur_token: shape (1, num_codebooks + 1, 1)
            curToken = nextToken.View(1, CodebooksNum + 1, 1);

            // Update previous_tokens: previous_tokens[:, i:i+1] = next_token
            previousTokens = previousTokens.SetRange(nextToken, .., i);

            // Check for end token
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

    private async Task<Tensor<int>> DecodeOneToken(Tensor<int> prompt, Tensor<int> inputPos, Tensor<int> previousTokens = null)
    {
        (var tokenLogits, var hiddenStates) = await _llama.Generate(prompt, inputPos);

        var codebooks = new List<int>() {
            await _sampling.Sample(
                tokenLogits,
                previousTokens?.Slice(0, ..)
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
            hiddenStates = _embeddings.Generate(newToken);
            using var logits = await _llama.GenerateFast(hiddenStates, codebookIndex);
            using var prevToken = previousTokens?.Slice(codebookIndex + 1, ..);
            newToken = await _sampling.Sample(logits, prevToken);

            codebooks.Add(newToken);
        }

        return new Tensor<int>(new TensorShape(codebooks.Count), codebooks.ToArray());
    }
}