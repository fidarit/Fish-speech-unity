using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using UnityEngine;

public class FishTokenizer
{
    private readonly Dictionary<byte[], int> mergeableRanks; // BPE token to rank
    private readonly Dictionary<string, int> allSpecialTokensWithIds; // Special token to ID
    private readonly Dictionary<int, string> idToToken; // ID to token for decoding
    private readonly int semanticBeginId;
    private readonly int semanticEndId;
    private readonly int[] semanticIdToTokenId; // Maps semantic IDs to token IDs
    private readonly Regex pattern;

    // Constants
    public const int TIKTOKEN_MAX_ENCODE_CHARS = 400_000;
    public const string BOS_TOKEN = "<|begin_of_text|>";
    public const string EOS_TOKEN = "<|end_of_text|>";
    public const string PAD_TOKEN = " ";
    public const string IM_START_TOKEN = "<|im_start|>";
    public const string IM_END_TOKEN = "<|im_end|>";
    public const string MODALITY_TEXT_TOKEN = "<|text|>";
    public const string MODALITY_VOICE_TOKEN = "<|voice|>";
    public const string MODALITY_INTERLEAVE_TOKEN = "<|interleave|>";

    private static readonly string[] PLACEHOLDER_TOKEN = { "<|placeholder:0|>", "<|placeholder:1|>", "<|placeholder:2|>", "<|placeholder:3|>" };
    private static readonly string[] SEMANTIC_TOKENS = Enumerable.Range(0, 1024).Select(i => $"<|semantic:{i}|>").ToArray();
    private static readonly string[] ALL_SPECIAL_TOKENS = new[] {
        BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, IM_START_TOKEN, IM_END_TOKEN,
        PLACEHOLDER_TOKEN[0], PLACEHOLDER_TOKEN[1], PLACEHOLDER_TOKEN[2], PLACEHOLDER_TOKEN[3],
        MODALITY_TEXT_TOKEN, MODALITY_VOICE_TOKEN, MODALITY_INTERLEAVE_TOKEN
    }.Concat(SEMANTIC_TOKENS).ToArray();

    public FishTokenizer(string modelPath)
    {
        mergeableRanks = LoadTiktokenBpe(modelPath);
        allSpecialTokensWithIds = new Dictionary<string, int>();
        idToToken = new Dictionary<int, string>();

        // Assign special token IDs
        int specialTokenBegin = mergeableRanks.Count;
        for (int i = 0; i < ALL_SPECIAL_TOKENS.Length; i++)
        {
            allSpecialTokensWithIds[ALL_SPECIAL_TOKENS[i]] = specialTokenBegin + i;
            idToToken[specialTokenBegin + i] = ALL_SPECIAL_TOKENS[i];
        }

        // Semantic ID mappings
        semanticIdToTokenId = new int[SEMANTIC_TOKENS.Length];
        for (int i = 0; i < SEMANTIC_TOKENS.Length; i++)
        {
            semanticIdToTokenId[i] = allSpecialTokensWithIds[SEMANTIC_TOKENS[i]];
        }
        semanticBeginId = allSpecialTokensWithIds[SEMANTIC_TOKENS[0]];
        semanticEndId = allSpecialTokensWithIds[SEMANTIC_TOKENS[^1]];

        // Initialize regex pattern (translated from FISH_TIKTOKEN_PATTERN)
        pattern = new Regex(
            @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|" +
            @"\p{P}|" +
            @"[^\r\n\p{L}\p{N}]?\p{L}+|" +
            @"\p{N}|" +
            @" ?[^\s\p{L}\p{N}]+[\r\n]*|" +
            @"\s*[\r\n]+|" +
            @"\s+(?!\S)|" +
            @"\s+",
            RegexOptions.Compiled
        );
    }

    public int SemanticBeginId => semanticBeginId;
    public int[] SemanticIdToTokenId => semanticIdToTokenId;

    private static Dictionary<byte[], int> LoadTiktokenBpe(string tiktokenBpeFile)
    {
        var data = new Dictionary<byte[], int>();
        string[] lines = File.ReadAllLines(tiktokenBpeFile);
        foreach (string line in lines)
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            string[] parts = line.Split(' ', 2);
            if (parts.Length != 2) continue;
            byte[] token = Convert.FromBase64String(parts[0]);
            if (int.TryParse(parts[1], out int rank))
            {
                data[token] = rank;
            }
        }
        return data;
    }

    public int GetTokenId(string token)
    {
        return allSpecialTokensWithIds.TryGetValue(token, out int id) ? id : -1;
    }

    public int[] Encode(string input, bool allowedSpecial = true)
    {
        if (string.IsNullOrEmpty(input)) 
            return Array.Empty<int>();

        // Split input into chunks to avoid exceeding max length
        var subs = new List<string>();
        for (int i = 0; i < input.Length; i += TIKTOKEN_MAX_ENCODE_CHARS)
        {
            int length = Math.Min(TIKTOKEN_MAX_ENCODE_CHARS, input.Length - i);
            subs.Add(input.Substring(i, length));
        }

        var result = new List<int>();

        foreach (string sub in subs)
        {
            // Split text using regex pattern
            var matches = pattern.Matches(sub);
            var tokens = matches.Cast<Match>().Select(m => m.Value).ToList();

            foreach (string token in tokens)
            {
                if (allowedSpecial && allSpecialTokensWithIds.TryGetValue(token, out var id))
                {
                    result.Add(id);
                    continue;
                }

                // Simple BPE encoding (mock; replace with actual BPE logic if available)
                byte[] bytes = Encoding.UTF8.GetBytes(token);
                if (mergeableRanks.TryGetValue(bytes, out int rank))
                {
                    result.Add(rank);
                    continue;
                }

                // Fallback: encode each character
                foreach (char c in token)
                {
                    bytes = Encoding.UTF8.GetBytes(c.ToString());
                    if (mergeableRanks.TryGetValue(bytes, out rank))
                    {
                        result.Add(rank);
                    }
                    else
                    {
                        Debug.LogWarning($"Unknown token: {c}");
                        result.Add(mergeableRanks.Count); // Fallback ID
                    }
                }
            }
        }

        return result.ToArray();
    }
}