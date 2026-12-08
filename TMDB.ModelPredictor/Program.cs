using CsvHelper;
using Microsoft.ML;
using TMDB.Shared;

string inputPath = args.Length > 0
    ? SolutionPaths.Resolve(args[0])
    : Path.Combine(SolutionPaths.Root, "data", "TMDB5000", "cleaned_ml_net", "tmdb_5000_movies_clean.csv");
string modelPath = args.Length > 1
    ? SolutionPaths.Resolve(args[1])
    : Path.Combine(SolutionPaths.Root, "artifacts", "tmdb_vote_average_sdca.onnx");
string predictionsPath = args.Length > 2
    ? SolutionPaths.Resolve(args[2])
    : Path.Combine(SolutionPaths.Root, "artifacts", "predictions.csv");

if (!File.Exists(inputPath)) throw new FileNotFoundException("Не знайдено очищений CSV.", inputPath);
if (!File.Exists(modelPath)) throw new FileNotFoundException("Не знайдено ONNX-модель. Спочатку запустіть TMDB.ModelTrainer.", modelPath);

var ml = new MLContext(seed: 42);
List<MovieModelInput> rows = MovieCsvReader.Read(inputPath);
IDataView inputData = ml.Data.LoadFromEnumerable(rows);

// Завантажуємо ONNX-граф і зіставляємо його входи з числовими полями MovieModelInput.
var onnxScorer = ml.Transforms.ApplyOnnxModel(
    // ConvertToOnnx names the graph's output tensor "Score.output".
    outputColumnNames: ["Score.output"],
    inputColumnNames: [
        nameof(MovieModelInput.Budget),
        nameof(MovieModelInput.Popularity),
        nameof(MovieModelInput.Revenue),
        nameof(MovieModelInput.Runtime),
        nameof(MovieModelInput.VoteCount)
    ],
    modelFile: modelPath);
ITransformer model = onnxScorer.Fit(inputData);
IDataView scoredData = model.Transform(inputData);
List<MovieScore> scores = ml.Data.CreateEnumerable<MovieScore>(scoredData, reuseRowObject: false).ToList();

string? directory = Path.GetDirectoryName(predictionsPath);
if (!string.IsNullOrEmpty(directory)) Directory.CreateDirectory(directory);
using (var writer = new StreamWriter(predictionsPath, false, new System.Text.UTF8Encoding(true)))
using (var csv = CsvWriter.Create(writer))
{
    csv.WriteField("id");
    csv.WriteField("title");
    csv.WriteField("actual_vote_average");
    csv.WriteField("predicted_vote_average");
    csv.EndRecord();

    for (int i = 0; i < rows.Count; i++)
    {
        csv.WriteField(rows[i].Id);
        csv.WriteField(rows[i].Title);
        csv.WriteField(rows[i].Label);
        csv.WriteField(scores[i].PredictedVoteAverage[0]);
        csv.EndRecord();
    }
}

Console.WriteLine($"Імпортована та застосована ONNX-модель: {modelPath}");
Console.WriteLine($"Створено прогнозів: {scores.Count:N0}");
Console.WriteLine($"Файл з прогнозами: {predictionsPath}");
Console.WriteLine("Перші 5 прогнозів (фактичний → прогноз):");
for (int i = 0; i < Math.Min(5, rows.Count); i++)
    Console.WriteLine($"{rows[i].Title}: {rows[i].Label:F2} → {scores[i].PredictedVoteAverage[0]:F2}");
