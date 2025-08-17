using System;
using System.Collections.Generic;
using System.Linq;

namespace Tiktoken
{
    /// <summary>
    /// 
    /// </summary>
    public class Encoder
    {
        private readonly CoreBpe _corePbe;
        private readonly HashSet<string> _specialTokensSet;
        private static readonly HashSet<string> EmptyHashSet = new();
    
        /// <summary>
        /// Enable cache for fast encoding.
        /// Default: true.
        /// </summary>
        public bool EnableCache
        {
            get => _corePbe.EnableCache;
            set => _corePbe.EnableCache = value;
        }

        /// <summary>
        /// 
        /// </summary>
        /// <param name="encoding"></param>
        public Encoder(Encoding encoding)
        {
            encoding = encoding ?? throw new ArgumentNullException(nameof(encoding));
        
            _corePbe = new CoreBpe(encoding.MergeableRanks, encoding.SpecialTokens, encoding.Pattern);
            _specialTokensSet = encoding.SpecialTokens.Keys.ToHashSet();
        }

        /// <summary>
        /// 
        /// </summary>
        /// <param name="text"></param>
        /// <returns></returns>
        /// <exception cref="InvalidOperationException"></exception>
        public IReadOnlyCollection<int> EncodeWithAllAllowedSpecial(string text)
        {
            return _corePbe.EncodeNative(
                text,
                allowedSpecial: _specialTokensSet,
                disallowedSpecial: EmptyHashSet);
        }

        /// <summary>
        /// 
        /// </summary>
        /// <param name="text"></param>
        /// <param name="allowedSpecial"></param>
        /// <returns></returns>
        /// <exception cref="InvalidOperationException"></exception>
        public IReadOnlyCollection<int> EncodeWithAllowedSpecial(
            string text,
            IReadOnlyCollection<string> allowedSpecial)
        {
            allowedSpecial = allowedSpecial ?? throw new ArgumentNullException(nameof(allowedSpecial));

            return _corePbe.EncodeNative(
                text,
                allowedSpecial: allowedSpecial.ToHashSet(),
                disallowedSpecial: _specialTokensSet.Except(allowedSpecial).ToHashSet());
        }
    }
}