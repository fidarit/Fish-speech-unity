using System;
using System.Collections.Generic;
using System.Linq;
using Unity.InferenceEngine;

public class Message
{
    public string Role; // "system", "user", "assistant"
    public List<IBasePart> Parts;
    public bool AddImStart;
    public bool AddImEnd;
    public bool CalLoss;
    public string Modality; // "text", "voice", "interleave", or null
    public bool IgnoreImStartLoss;

    private static readonly Dictionary<string, string> ModalityTokens = new()
    {
        { "text", "<|text|>" },
        { "voice", "<|voice|>" },
        { "interleave", "<|interleave|>" }
    };

    public Message(string role, List<IBasePart> parts = null, bool addImStart = true, bool addImEnd = true, bool calLoss = false, string modality = null, bool ignoreImStartLoss = true)
    {
        Role = role;
        Parts = parts ?? new List<IBasePart>();
        AddImStart = addImStart;
        AddImEnd = addImEnd;
        CalLoss = calLoss;
        Modality = modality;
        IgnoreImStartLoss = ignoreImStartLoss;
    }

    public EncodedMessage Encode(FishTokenizer tokenizer)
    {
        var allTokens = new List<int[]>();
        var allLabels = new List<int[]>();
        var vqMasks = new List<bool[]>();
        var vqParts = new List<int[][]>();

        // Copy parts and add modality tokens
        var parts = new List<IBasePart>(Parts);
        if (AddImStart)
        {
            string modalityToken = Modality != null && ModalityTokens.ContainsKey(Modality) ? ModalityTokens[Modality] : "";
            parts.Insert(0, new TextPart($"<|im_start|>{Role}\n{modalityToken}"));
        }
        if (AddImEnd)
        {
            parts.Add(new TextPart("<|im_end|>"));
        }

        foreach (var part in parts)
        {
            int[] tokens;
            bool[] vqMask;
            if (part is TextPart textPart)
            {
                tokens = tokenizer.Encode(textPart.Text);
                vqMask = new bool[tokens.Length]; // All false for text
            }
            else if (part is VQPart vqPart)
            {
                tokens = vqPart.Codes[0].Select(i => tokenizer.SemanticIdToTokenId[i]).ToArray();
                vqMask = Enumerable.Repeat(true, tokens.Length).ToArray();
                vqParts.Add(vqPart.Codes);
            }
            else
            {
                throw new ArgumentException($"Unsupported part type: {part.GetType()}");
            }

            allTokens.Add(tokens);
            vqMasks.Add(vqMask);

            if (CalLoss)
            {
                allLabels.Add((int[])tokens.Clone());
            }
            else
            {
                allLabels.Add(Enumerable.Repeat(-100, tokens.Length).ToArray());
            }
        }

        // Concatenate arrays
        int totalLength = allTokens.Sum(t => t.Length);
        var tokensConcat = new int[totalLength];
        var labelsConcat = new int[totalLength];
        var vqMasksConcat = new bool[totalLength];
        int offset = 0;
        for (int i = 0; i < allTokens.Count; i++)
        {
            Array.Copy(allTokens[i], 0, tokensConcat, offset, allTokens[i].Length);
            Array.Copy(allLabels[i], 0, labelsConcat, offset, allLabels[i].Length);
            Array.Copy(vqMasks[i], 0, vqMasksConcat, offset, vqMasks[i].Length);
            offset += allTokens[i].Length;
        }

        // Apply ignore_im_start_loss
        if (IgnoreImStartLoss && AddImStart)
        {
            Array.Fill(labelsConcat, -100, 0, allTokens[0].Length);
        }

        return new EncodedMessage(
            tokens: tokensConcat,
            labels: labelsConcat,
            vqMaskTokens: vqMasksConcat,
            vqMaskLabels: vqMasksConcat,
            vqParts: vqParts,
            vqRequireLosses: vqParts.Select(_ => CalLoss).ToArray()
        );
    }
}
