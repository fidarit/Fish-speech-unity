using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Text.RegularExpressions;

namespace Tiktoken
{
    /// <summary>
    /// 
    /// </summary>
    public class CoreBpe
    {
        private IReadOnlyDictionary<string, int> SpecialTokensEncoder { get; set; }
        private IReadOnlyDictionary<byte[], int> Encoder { get; set; }
        private Dictionary<string, int> FastEncoder { get; set; }

        internal bool EnableCache { get; set; } = true;
        private ConcurrentDictionary<string, IReadOnlyCollection<int>> FastCache { get; set; } = new();
        private ConcurrentDictionary<string, int> FastCacheCounts { get; set; } = new();

        private Regex SpecialRegex { get; set; }
        private Regex Regex { get; set; }

        private Dictionary<int, byte[]> Decoder { get; set; }
        private Dictionary<int, string> SpecialTokensDecoder { get; set; }

        /// <summary>
        /// 
        /// </summary>
        /// <param name="encoder"></param>
        /// <param name="specialTokensEncoder"></param>
        /// <param name="pattern"></param>
        public CoreBpe(
            IReadOnlyDictionary<byte[], int> encoder,
            IReadOnlyDictionary<string, int> specialTokensEncoder,
            string pattern)
        {
            encoder = encoder ?? throw new ArgumentNullException(nameof(encoder));
            specialTokensEncoder = specialTokensEncoder ?? throw new ArgumentNullException(nameof(specialTokensEncoder));
            pattern = pattern ?? throw new ArgumentNullException(nameof(pattern));
        
            Encoder = encoder;
            FastEncoder = Encoder
                .ToDictionary(
                    static x =>
                    {
                        Span<char> chars = stackalloc char[x.Key.Length];
                        for (var i = 0; i < x.Key.Length; i++)
                        {
                            chars[i] = (char)x.Key[i];
                        }
                        return new string(chars);
                    },

                    static x => x.Value);
            SpecialTokensEncoder = specialTokensEncoder;
        
            Regex = new Regex(pattern, RegexOptions.Compiled);
            SpecialRegex = new Regex("(" + string.Join("|", specialTokensEncoder.Keys.Select(Regex.Escape)) + ")", RegexOptions.Compiled);

            Decoder = Encoder
                .ToDictionary(
                    static x => x.Value,
                    static x => x.Key);
            SpecialTokensDecoder = specialTokensEncoder
                .ToDictionary(
                    static x => x.Value,
                    static x => x.Key);
        }

        /// <summary>
        /// 
        /// </summary>
        /// <param name="text"></param>
        /// <param name="allowedSpecial"></param>
        /// <param name="disallowedSpecial"></param>
        /// <returns></returns>
        public IReadOnlyCollection<int> EncodeNative(
            string text,
            HashSet<string> allowedSpecial,
            HashSet<string> disallowedSpecial)
        {
            text = text ?? throw new ArgumentNullException(nameof(text));
            allowedSpecial = allowedSpecial ?? throw new ArgumentNullException(nameof(allowedSpecial));
            disallowedSpecial = disallowedSpecial ?? throw new ArgumentNullException(nameof(disallowedSpecial));
        
            var tokens = new List<int>();

            var specialTokens = new List<(int Index, int Length)>(capacity: 32);
            foreach (Match match in SpecialRegex.Matches(text))
            {
                var value = match.Value;

                if (disallowedSpecial.Contains(value))
                {
                    throw new InvalidOperationException(value);
                }
                if (allowedSpecial.Contains(value))
                {
                    specialTokens.Add((match.Index, match.Length));
                }
                else
                {
                    throw new InvalidOperationException("Invalid special token sets");
                }
            }
            specialTokens.Add((Index: text.Length, Length: 0));

            var start = 0;
            foreach (var (specialStart, specialLength) in specialTokens)
            {
                foreach (Match match in Regex.Matches(text[start..specialStart]))
                {
                    var matchValue = match.Value;
                    var fastKey = matchValue;

                    if (FastEncoder.TryGetValue(fastKey, out var fastToken))
                    {
                        tokens.Add(fastToken);
                        continue;
                    }
                    if (EnableCache && FastCache.TryGetValue(fastKey, out var fastTokens))
                    {
                        tokens.AddRange(fastTokens);
                        continue;
                    }

                    var piece = System.Text.Encoding.UTF8.GetBytes(matchValue);

                    if (Encoder.TryGetValue(piece, out var token))
                    {
                        tokens.Add(token);
                        continue;
                    }
                
                    var pair = BytePairEncoding.BytePairEncode(piece, Encoder);
                    tokens.AddRange(pair);

                    if (EnableCache)
                    {
                        FastCache[fastKey] = pair;
                    }
                }

                if (specialLength != 0)
                {
                    start = specialStart + specialLength;
                
                    var piece = text.Substring(specialStart, specialLength);

                    var token = SpecialTokensEncoder[piece];
                    tokens.Add(token);
                }
            }

            return tokens;
        }
    }
}