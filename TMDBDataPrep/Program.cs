using System.Globalization;
using System.Text;
using System.Text.Json;
using CsvHelper;
using Microsoft.ML;
using Microsoft.ML.Data;
using TMDB.Shared;

string dataDirectory = args.Length > 0
    ? SolutionPaths.Resolve(args[0])
    : Path.Combine(SolutionPaths.Root, "data", "TMDB5000");
string outputDirectory = args.Length > 1
    ? SolutionPaths.Resolve(args[1])
    : Path.Combine(dataDirectory, "cleaned_ml_net");

string moviesPath = Path.Combine(dataDirectory, "tmdb_5000_movies.csv");
string creditsPath = Path.Combine(dataDirectory, "tmdb_5000_credits.csv");
if (!File.Exists(moviesPath) || !File.Exists(creditsPath))
{
    throw new FileNotFoundException(
        "Не знайдено обидва вхідні CSV. Передайте шлях до папки з " +
        "tmdb_5000_movies.csv і tmdb_5000_credits.csv як перший аргумент.");
}

Directory.CreateDirectory(outputDirectory);

var movies = CsvTable.Read(moviesPath);
var credits = CsvTable.Read(creditsPath);

// У стандартному TMDB 5000 це безперервні числові ознаки.
// Ідентифікатор id навмисно не включено до масштабу.
string[] featureColumns = ["budget", "popularity", "revenue", "runtime", "vote_average", "vote_count"];
foreach (string column in featureColumns)
{
    if (!movies.Headers.Contains(column, StringComparer.OrdinalIgnoreCase))
        throw new InvalidDataException($"У файлі movies немає очікуваного числового стовпця '{column}'.");
}

movies.Clean(requiredColumns: ["id", "title"], numericColumns: featureColumns, idColumns: ["id"]);
credits.Clean(requiredColumns: ["movie_id"], numericColumns: [], idColumns: ["movie_id"]);

string moviesCleanPath = Path.Combine(outputDirectory, "tmdb_5000_movies_clean.csv");
string creditsCleanPath = Path.Combine(outputDirectory, "tmdb_5000_credits_clean.csv");
string moviesNormalizedPath = Path.Combine(outputDirectory, "tmdb_5000_movies_normalized.csv");

movies.Write(moviesCleanPath);
credits.Write(creditsCleanPath);
NormalizeMoviesWithMlNet(movies, featureColumns, moviesNormalizedPath);

Console.WriteLine($"Очищені movies: {movies.Rows.Count:N0} рядків → {moviesCleanPath}");
Console.WriteLine($"Очищені credits: {credits.Rows.Count:N0} рядків → {creditsCleanPath}");
Console.WriteLine($"Нормалізовані movies → {moviesNormalizedPath}");
Console.WriteLine("Текстові пропуски заповнено значенням 'none'; рядки з пропущеними описовими полями збережено.");

static void NormalizeMoviesWithMlNet(CsvTable movies, string[] featureColumns, string outputPath)
{
    var ml = new MLContext(seed: 1);
    var sourceRows = movies.Rows.Select(row => new NumericMovie
    {
        Features = featureColumns.Select(column =>
            float.Parse(row[column], NumberStyles.Float, CultureInfo.InvariantCulture)).ToArray()
    }).ToList();

    IDataView data = ml.Data.LoadFromEnumerable(sourceRows);
    var pipeline = ml.Transforms.NormalizeMeanVariance(nameof(NumericMovie.Features));
    ITransformer transformer = pipeline.Fit(data);
    IDataView normalizedData = transformer.Transform(data);
    List<NumericMovie> normalizedRows = ml.Data
        .CreateEnumerable<NumericMovie>(normalizedData, reuseRowObject: false)
        .ToList();

    var output = new CsvTable(movies.Headers, movies.Rows.Select(row => new Dictionary<string, string>(row, StringComparer.OrdinalIgnoreCase)).ToList());
    for (int rowIndex = 0; rowIndex < output.Rows.Count; rowIndex++)
    {
        for (int featureIndex = 0; featureIndex < featureColumns.Length; featureIndex++)
        {
            output.Rows[rowIndex][featureColumns[featureIndex]] = normalizedRows[rowIndex].Features[featureIndex]
                .ToString("G9", CultureInfo.InvariantCulture);
        }
    }
    output.Write(outputPath);
}

public sealed class NumericMovie
{
    [VectorType(6)]
    public float[] Features { get; set; } = new float[6];
}

public sealed class CsvTable
{
    public List<string> Headers { get; }
    public List<Dictionary<string, string>> Rows { get; }

    public CsvTable(List<string> headers, List<Dictionary<string, string>> rows)
    {
        Headers = headers;
        Rows = rows;
    }

    public static CsvTable Read(string path)
    {
        using var reader = new StreamReader(path, Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
        using var csv = CsvReader.Create(reader);
        bool hasRow = csv.Read();
        var headers = csv.Headers.Select(header => header.Trim()).ToList();
        if (headers.Count == 0)
            throw new InvalidDataException($"CSV-файл порожній або не має заголовків: {path}");

        var rows = new List<Dictionary<string, string>>();
        while (hasRow)
        {
            var row = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            for (int i = 0; i < headers.Count; i++)
                row[headers[i]] = csv.GetString(i).Trim();
            rows.Add(row);
            hasRow = csv.Read();
        }
        return new CsvTable(headers, rows);
    }

    public void Clean(string[] requiredColumns, string[] numericColumns, string[] idColumns)
    {
        foreach (string column in requiredColumns.Concat(numericColumns).Concat(idColumns))
        {
            if (!Headers.Contains(column, StringComparer.OrdinalIgnoreCase))
                throw new InvalidDataException($"У CSV немає обов’язкового стовпця '{column}'.");
        }

        // Вилучаються лише дублікати та записи, які неможливо ідентифікувати за ключовими полями.
        var seen = new HashSet<string>(StringComparer.Ordinal);
        Rows.RemoveAll(row =>
        {
            bool missingRequired = requiredColumns.Any(column => string.IsNullOrWhiteSpace(row[column]));
            string fingerprint = JsonSerializer.Serialize(Headers.Select(header => row[header]));
            return missingRequired || !seen.Add(fingerprint);
        });

        // Числові пропуски замінюємо медіаною; key/id не масштабується і не використовується як ознака.
        foreach (string column in numericColumns)
        {
            var values = Rows
                .Select(row => TryParseNumber(row[column], out double value) ? (double?)value : null)
                .Where(value => value.HasValue)
                .Select(value => value!.Value)
                .OrderBy(value => value)
                .ToArray();

            if (values.Length == 0)
                throw new InvalidDataException($"У числовому стовпці '{column}' немає жодного значення для обчислення медіани.");

            double median = values.Length % 2 == 1
                ? values[values.Length / 2]
                : (values[values.Length / 2 - 1] + values[values.Length / 2]) / 2.0;

            foreach (var row in Rows)
            {
                if (!TryParseNumber(row[column], out double parsed))
                    parsed = median;
                row[column] = parsed.ToString("G17", CultureInfo.InvariantCulture);
            }
        }

        // Усі інші відсутні текстові значення, наприклад homepage, genres, cast чи crew, позначаємо 'none'.
        foreach (var row in Rows)
        {
            foreach (string header in Headers)
            {
                if (idColumns.Contains(header, StringComparer.OrdinalIgnoreCase) ||
                    numericColumns.Contains(header, StringComparer.OrdinalIgnoreCase))
                    continue;
                if (string.IsNullOrWhiteSpace(row[header]))
                    row[header] = "none";
            }
        }
    }

    public void Write(string path)
    {
        using var writer = new StreamWriter(path, false, new UTF8Encoding(encoderShouldEmitUTF8Identifier: true));
        using var csv = CsvWriter.Create(writer);
        foreach (string header in Headers)
            csv.WriteField(header);
        csv.EndRecord();

        foreach (var row in Rows)
        {
            foreach (string header in Headers)
                csv.WriteField(row.GetValueOrDefault(header, "none"));
            csv.EndRecord();
        }
    }

    private static bool TryParseNumber(string value, out double number) =>
        double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out number) && double.IsFinite(number);
}
