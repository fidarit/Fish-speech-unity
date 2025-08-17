using System.Linq;
using System.Threading;
using Unity.InferenceEngine;
using UnityEngine;

public class Text2Semantic
{
    public const int CodebooksNum = FishSpeech.CodebooksNum;
    public const int MaxSeqLen = FishSpeech.MaxSeqLen;
    public const int PrevTokensWinSize = 16;

    private readonly Llama _llama;

    private FishTokenizer _tokenizer;

    public Text2Semantic(Llama llama)
    {
        _llama = llama;
    }

    public void Initialize(FishTokenizer tokenizer)
    {
        _tokenizer = tokenizer;
    }

    public async Awaitable<Tensor<int>> Generate(
        Tensor<int> prompt,
        int maxNewTokens,
        CancellationToken cancellationToken)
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

        seq.SetRange(prompt, .., ..promptLength);
        prompt.View_(1, codebookDim, -1);
        using var inputPos = new Tensor<int>(new TensorShape(promptLength), Enumerable.Range(0, promptLength).ToArray());
        using var prevTokens = new Tensor<int>(new TensorShape(codebookDim, PrevTokensWinSize));
        using var nextToken = await _llama.Generate(prompt, inputPos, prevTokens, cancellationToken);

        seq.SetRange(nextToken, .., promptLength..(promptLength + 1));

        nextToken.View_(1, codebookDim, -1);
        using var nextTokens = await DecodeNTokens(nextToken, promptLength, maxNewTokens - 1, cancellationToken);

        seq = seq.Slice(.., ..(promptLength + 1 + nextTokens.shape[1]));
        seq.SetRange(nextTokens, .., (promptLength + 1)..);

        return seq;
    }

    private async Awaitable<Tensor<int>> DecodeNTokens(
        Tensor<int> curToken,
        int inputPos,
        int newTokensNum,
        CancellationToken cancellationToken)
    {
        // Initialize previous_tokens: shape (num_codebooks + 1, max_seq_len)
        using var previousTokens = new Tensor<int>(new TensorShape(CodebooksNum + 1, MaxSeqLen), clearOnInit: true);
        var imEndTokenId = _tokenizer.GetTokenId(FishTokenizer.IM_END_TOKEN);

        for (int i = 0; i < newTokensNum; i++)
        {
            if (i > 0 && i % 10 == 9)
                Debug.Log($"{i + 1} / {newTokensNum}\t- {100 * (i + 1) / newTokensNum}%");

            // Compute window
            using var window = i < PrevTokensWinSize 
                ? previousTokens.Slice(.., ..PrevTokensWinSize) 
                : previousTokens.Slice(.., (i - PrevTokensWinSize)..i);

            using var inputPosTensor = new Tensor<int>(new TensorShape(1), new[] { inputPos });

            // Call DecodeOneTokenAR
            var nextToken = await _llama.Generate(
                curToken,
                inputPosTensor,
                window,
                cancellationToken
            );

            inputPos++;

            curToken.Dispose();

            // Update previous_tokens: previous_tokens[:, i:i+1] = next_token
            previousTokens.SetRange(nextToken, .., i..(i + 1));

            // Update cur_token: shape (1, num_codebooks + 1, 1)
            nextToken.View_(1, CodebooksNum + 1, -1);
            curToken = nextToken;

            // Check for end token
            if (curToken[0, 0, 0] == imEndTokenId)
            {
                newTokensNum = i + 1;
                break;
            }
        }

        curToken.Dispose();

        // Return previous_tokens[:, :i+1]
        return previousTokens.Slice(.., ..newTokensNum);
    }
}