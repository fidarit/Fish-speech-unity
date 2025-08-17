using System;
using System.Collections.Generic;
using Bytes = System.ReadOnlyMemory<byte>;

namespace Tiktoken
{
    /// <summary>
    /// 
    /// </summary>
    public static class BytePairEncoding
    {
        private static byte[] GetSlice(this Bytes bytes, int from, int to)
        {
            return bytes[from..to].ToArray();
        }
    
        private static int GetLength(this Bytes bytes)
        {
            return bytes.Length;
        }
    
        private static bool TryFindMinRank(Span<int> partsRanks, int count, out int result)
        {
            result = 0;
            var minRank = int.MaxValue;
            for (var i = 0; i < count; i++)
            {
                if (partsRanks[i] < minRank)
                {
                    minRank = partsRanks[i];
                    result = i;
                }
            }
        
            return minRank != int.MaxValue;
        }

        private static int GetRank(
            int startIdx,
            Span<int> partsIndexes,
            int count,
            Bytes piece,
            IReadOnlyDictionary<byte[], int> ranks,
            int length)
        {
            if (startIdx + length < count)
            {
                var from = partsIndexes[startIdx];
                var to = partsIndexes[startIdx + length];
                var slice = piece.GetSlice(from, to);
                if (ranks.TryGetValue(slice, out var rank))
                {
                    return rank;
                }
            }
        
            return int.MaxValue;
        }
    
        private static int FindParts(
            Bytes piece,
            Span<int> partsIndexes,
            IReadOnlyDictionary<byte[], int> ranks)
        {
            var partsLength = piece.GetLength() + 1;
            Span<int> partsRanks = stackalloc int [partsLength];
            for (var i = 0; i < partsLength; i++)
            {
                partsIndexes[i] = i;
                partsRanks[i] = int.MaxValue;
            }
            for (var i = 0; i < partsLength - 2; i++)
            {
                partsRanks[i] = GetRank(i, partsIndexes, partsLength, piece, ranks, length: 2);
            }
        
            var count = partsLength - 1;
            while (true)
            {
                if (!TryFindMinRank(partsRanks, count, out var i))
                {
                    break;
                }
            
                partsRanks[i] = GetRank(i, partsIndexes, count + 1, piece, ranks, length: 3);
                if (i > 0)
                {
                    partsRanks[i - 1] = GetRank(i - 1, partsIndexes, count + 1, piece, ranks, length: 3);
                }
                for (var j = i + 1; j < count; j++)
                {
                    partsIndexes[j] = partsIndexes[j + 1];
                    partsRanks[j] = partsRanks[j + 1];
                }
                count--;
            }
        
            return count;
        }
    
        internal static List<int> BytePairEncode(Bytes piece, IReadOnlyDictionary<byte[], int> ranks)
        {
            var partsLength = piece.GetLength() + 1;
            Span<int> partsIndexes = stackalloc int [partsLength];
            var count = FindParts(piece, partsIndexes, ranks);
        
            var outList = new List<int>(count);
            for (var i = 0; i < count; i++)
            {
                var from = partsIndexes[i];
                var to = partsIndexes[i + 1];
                var slice = piece.GetSlice(from, to);
            
                outList.Add(ranks[slice]);
            }
        
            return outList;
        }
    }
}