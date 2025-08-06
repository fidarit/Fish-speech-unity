using System;
using System.Collections.Generic;
using System.Linq;
using Unity.InferenceEngine;


public class Conversation
{
    public List<Message> Messages;

    public Conversation(List<Message> messages = null)
    {
        Messages = messages ?? new List<Message>();
    }

    public Conversation(params Message[] messages)
    {
        Messages = new List<Message>(messages);
    }

    public EncodedMessage Encode(FishTokenizer tokenizer, bool addShift = true, string[] ignoreLossTokens = null)
    {
        ignoreLossTokens = ignoreLossTokens ?? new string[0];
        var tokens = new List<int[]>();
        var labels = new List<int[]>();
        var vqMaskTokens = new List<bool[]>();
        var vqMaskLabels = new List<bool[]>();
        var vqParts = new List<int[][]>();
        var vqRequireLosses = new List<bool>();

        var ignoreLossTokenIds = ignoreLossTokens.Select(t => tokenizer.GetTokenId(t)).ToArray();

        foreach (var message in Messages)
        {
            var encoded = message.Encode(tokenizer);
            tokens.Add(encoded.Tokens);
            labels.Add(encoded.Labels);
            vqMaskTokens.Add(encoded.VqMaskTokens);
            vqMaskLabels.Add(encoded.VqMaskLabels);
            vqParts.AddRange(encoded.VqParts);
            vqRequireLosses.AddRange(Enumerable.Repeat(message.CalLoss, encoded.VqParts.Count));
        }

        // Concatenate arrays
        var totalLength = tokens.Sum(t => t.Length);
        var tokensConcat = new int[totalLength];
        var labelsConcat = new int[totalLength];
        var vqMaskTokensConcat = new bool[totalLength];
        var vqMaskLabelsConcat = new bool[totalLength];
        int offset = 0;
        for (int i = 0; i < tokens.Count; i++)
        {
            Array.Copy(tokens[i], 0, tokensConcat, offset, tokens[i].Length);
            Array.Copy(labels[i], 0, labelsConcat, offset, labels[i].Length);
            Array.Copy(vqMaskTokens[i], 0, vqMaskTokensConcat, offset, vqMaskTokens[i].Length);
            Array.Copy(vqMaskLabels[i], 0, vqMaskLabelsConcat, offset, vqMaskLabels[i].Length);
            offset += tokens[i].Length;
        }

        // Apply shift
        if (addShift)
        {
            tokensConcat = tokensConcat.Take(totalLength - 1).ToArray();
            labelsConcat = labelsConcat.Skip(1).ToArray();
            vqMaskTokensConcat = vqMaskTokensConcat.Take(totalLength - 1).ToArray();
            vqMaskLabelsConcat = vqMaskLabelsConcat.Skip(1).ToArray();
        }

        // Apply ignore_loss_tokens
        foreach (int tokenId in ignoreLossTokenIds)
        {
            if (tokenId != -100 && tokenId != 0) // Assuming 0 is invalid token ID
            {
                for (int i = 0; i < labelsConcat.Length; i++)
                {
                    if (labelsConcat[i] == tokenId)
                    {
                        labelsConcat[i] = -100;
                    }
                }
            }
        }

        return new EncodedMessage(
            tokens: tokensConcat,
            labels: labelsConcat,
            vqMaskTokens: vqMaskTokensConcat,
            vqMaskLabels: vqMaskLabelsConcat,
            vqParts: vqParts,
            vqRequireLosses: vqRequireLosses.ToArray()
        );
    }

    public Tensor<int> EncodeForInference(FishTokenizer tokenizer, int numCodebooks)
    {
        var encoded = Encode(tokenizer, addShift: false);
        int totalLength = encoded.Tokens.Length;
        var tokens = new Tensor<int>(new(totalLength), encoded.Tokens);

        var values = new Tensor<int>(new(numCodebooks + 1, totalLength));
        values = values.SetRange(tokens, 0..1, ..);

        if (encoded.VqParts == null || encoded.VqParts.Count == 0)
        {
            return values;
        }

        // Concatenate VQ parts
        int vqLength = encoded.VqParts.Sum(p => p[0].Length);
        var vqPartsConcat = new int[numCodebooks][];
        for (int i = 0; i < numCodebooks; i++)
        {
            vqPartsConcat[i] = new int[vqLength];
            int offset = 0;
            foreach (var part in encoded.VqParts)
            {
                Array.Copy(part[i], 0, vqPartsConcat[i], offset, part[i].Length);
                offset += part[i].Length;
            }
        }

        // Apply VQ parts to values
        int vqIndex = 0;
        for (int i = 0; i < totalLength; i++)
        {
            if (encoded.VqMaskTokens[i])
            {
                values[0, i] = vqPartsConcat[0][vqIndex] + tokenizer.SemanticBeginId;
                for (int j = 1; j <= numCodebooks; j++)
                {
                    values[j, i] = vqPartsConcat[j - 1][vqIndex];
                }
                vqIndex++;
            }
        }

        return values;
    }
}