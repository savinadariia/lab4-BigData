using CsvHelper;
using Microsoft.ML.Data;

namespace TMDB.Shared;

/// <summary>Одна підготовлена запись TMDB з цільовим значенням і числовими ознаками.</summary>
[CsvRecord]
public sealed partial class MovieModelInput
{
    [CsvColumn("id")]
    public string Id { get; set; } = "";

    [CsvColumn("title")]
    public string Title { get; set; } = "";

    [CsvColumn("budget")]
    public float Budget { get; set; }

    [CsvColumn("popularity")]
    public float Popularity { get; set; }

    [CsvColumn("revenue")]
    public float Revenue { get; set; }

    [CsvColumn("runtime")]
    public float Runtime { get; set; }

    [CsvColumn("vote_count")]
    public float VoteCount { get; set; }

    [CsvColumn("vote_average")]
    [ColumnName("Label")]
    public float Label { get; set; }
}

public sealed class MovieScore
{
    [ColumnName("Score")]
    [VectorType(1)]
    public float[] PredictedVoteAverage { get; set; } = Array.Empty<float>();
}

public sealed class MovieScoredRow
{
    public string Id { get; set; } = "";
    public string Title { get; set; } = "";
    public float Label { get; set; }

    [ColumnName("Score")]
    public float PredictedVoteAverage { get; set; }
}
