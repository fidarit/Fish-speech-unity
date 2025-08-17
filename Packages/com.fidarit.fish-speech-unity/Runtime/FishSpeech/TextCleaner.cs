using System.Collections.Generic;
using System.Linq;
using System.Text.RegularExpressions;

public static class TextCleaner
{
    private static readonly Dictionary<string, string> SymbolsMapping = new Dictionary<string, string>
    {
        { "‘", "'" },
        { "’", "'" }
    };

    private static readonly string ReplaceSymbolPattern = string.Join("|", SymbolsMapping.Keys.Select(Regex.Escape));
    private static readonly Regex ReplaceSymbolRegex = new(ReplaceSymbolPattern, RegexOptions.Compiled);
    private static readonly Regex EmojiRegex = new(
        @"\p{Cs}\p{Cs}|" +                  // Суррогатные пары (эмодзи вне BMP)
        @"[\u2600-\u26FF\u2700-\u27BF]|" +  // Основные символы
        @"[\uD83C][\uDF00-\uDFFF]|" +       // Диапазон 1F300-1F3FF
        @"[\uD83D][\uDC00-\uDE4F]|" +       // Диапазон 1F400-1F64F
        @"[\uD83D][\uDE80-\uDEFF]|" +       // Диапазон 1F680-1F6FF
        @"[\uD83E][\uDD00-\uDDFF]|" +       // Диапазон 1F900-1F9FF
        @"[\uD83E][\uDE70-\uDEFF]|" +       // Диапазон 1FA70-1FAFF
        @"[\uD83C][\uDDE6-\uDDFF]|" +       // Флаги стран
        @"(?:\u200D[\uD83C-\uD83E][\uDC00-\uDFFF])+",  // Комбинированные эмодзи
        RegexOptions.Compiled);
    private static readonly Regex ContinuousPunctuationRegex = new(@"[,]{2,}", RegexOptions.Compiled);

    public static string CleanText(string text)
    {
        if (string.IsNullOrEmpty(text))
            return text;

        // Strip whitespace
        text = text.Trim();

        // Replace symbols (e.g., curly quotes with straight quotes)
        text = ReplaceSymbolRegex.Replace(text, match => SymbolsMapping[match.Value]);

        // Remove emojis
        text = EmojiRegex.Replace(text, "");

        // Replace continuous commas with a single comma
        text = ContinuousPunctuationRegex.Replace(text, ",");

        return text;
    }
}