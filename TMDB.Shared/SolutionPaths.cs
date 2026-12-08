namespace TMDB.Shared;

/// <summary>Resolves data and artifact paths relative to the solution folder.</summary>
public static class SolutionPaths
{
    public static string Root { get; } = FindRoot();

    public static string Resolve(string path)
    {
        string fullPath = Path.IsPathRooted(path)
            ? path
            : Path.Combine(Root, path);
        return Path.GetFullPath(fullPath);
    }

    private static string FindRoot()
    {
        DirectoryInfo? directory = new(AppContext.BaseDirectory);
        while (directory is not null)
        {
            if (Directory.EnumerateFiles(directory.FullName, "*.sln", SearchOption.TopDirectoryOnly).Any())
                return directory.FullName;
            directory = directory.Parent;
        }

        throw new DirectoryNotFoundException(
            "Не знайдено кореневу папку solution з файлом .sln. Запустіть застосунок зі структури solution.");
    }
}
