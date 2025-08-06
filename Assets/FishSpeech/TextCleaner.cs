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
        @"[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF]+",
        RegexOptions.Compiled | RegexOptions.IgnoreCase
    );
    private static readonly Regex ContinuousPunctuationRegex = new Regex(@"[,]{2,}", RegexOptions.Compiled);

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