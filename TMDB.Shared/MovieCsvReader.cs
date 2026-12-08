using CsvHelper;

namespace TMDB.Shared;

public static class MovieCsvReader
{
    public static List<MovieModelInput> Read(string path)
    {
        using var reader = new StreamReader(path);
        using var csv = CsvReader.Create(reader);
        return csv.GetRecords<MovieModelInput>().ToList();
    }
}
