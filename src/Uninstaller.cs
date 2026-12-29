// Shared by the app and its installer: where things are, and how to take them away again.
using System;
using System.Diagnostics;
using System.IO;
using System.Threading;
using System.Windows;
using Microsoft.Win32;

static class Uninstaller
{
    public const string Name = "UMI Checker";
    public const string MutexName = "Local\\UmiCalibrationChecker";
    public const string Marker = "installed.txt"; // only a folder that the installer made is ever cleaned up
    public const string Key = "Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\UMI Checker";

    public static string[] Shortcuts()
    {
        return new[] { Environment.SpecialFolder.DesktopDirectory, Environment.SpecialFolder.Programs }
            .ConvertAll(f => Path.Combine(Environment.GetFolderPath(f), Name + ".lnk"));
    }
    static TOut[] ConvertAll<TIn, TOut>(this TIn[] from, Converter<TIn, TOut> convert) { return Array.ConvertAll(from, convert); }

    public static bool AppIsOpen()
    {
        Mutex m;
        if (!Mutex.TryOpenExisting(MutexName, out m)) return false;
        m.Dispose(); return true;
    }

    public static string Target(string shortcut)
    {
        dynamic shell = Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
        return (string)shell.CreateShortcut(shortcut).TargetPath;
    }

    public static void Run(string root)
    {
        if (!File.Exists(Path.Combine(root, Marker))) { MessageBox.Show("This copy was not put here by the installer. Delete its folder to remove it.", Name); return; }
        if (AppIsOpen()) { MessageBox.Show("Close UMI Checker first, then uninstall it.", Name); return; }
        var answer = MessageBox.Show("Remove UMI Checker from this computer?\n\nYes: remove it and keep your past reports.\nNo: remove it and delete your past reports too.\n\nYour videos are not touched.",
            "Uninstall UMI Checker", MessageBoxButton.YesNoCancel, MessageBoxImage.Question, MessageBoxResult.Yes);
        if (answer == MessageBoxResult.Cancel || answer == MessageBoxResult.None) return;
        Remove(root, answer == MessageBoxResult.No);
    }

    public static void Remove(string root, bool reports)
    {
        var app = Path.Combine(root, Name + ".exe");
        foreach (var link in Shortcuts())
            try { if (File.Exists(link) && string.Equals(Target(link), app, StringComparison.OrdinalIgnoreCase)) File.Delete(link); } catch (Exception) { }
        using (var key = Registry.CurrentUser.OpenSubKey(Key))
            if (key != null && string.Equals(key.GetValue("InstallLocation") as string, root, StringComparison.OrdinalIgnoreCase)) Registry.CurrentUser.DeleteSubKeyTree(Key, false);
        Clear(root);
        var checker = Path.Combine(root, "umi-calibration-check");
        var results = Path.Combine(checker, "results");
        if (reports && Directory.Exists(results)) Directory.Delete(results, true);
        if (Directory.Exists(checker) && Directory.GetFileSystemEntries(checker).Length == 0) Directory.Delete(checker);
        if (Directory.Exists(Path.Combine(root, "system"))) Directory.Delete(Path.Combine(root, "system"), true);
        File.Delete(Path.Combine(root, Marker));
        // A running program cannot delete itself. rmdir without /s removes the folder only when it is empty.
        Process.Start(new ProcessStartInfo("cmd.exe", "/c ping -n 3 127.0.0.1 >nul & del \"" + app + "\" & rmdir \"" + root + "\"")
            { CreateNoWindow = true, UseShellExecute = false, WorkingDirectory = Path.GetTempPath() });
    }

    /// <summary>Removes the program files, and leaves the results and the app itself.</summary>
    public static void Clear(string root)
    {
        var checker = Path.Combine(root, "umi-calibration-check");
        foreach (var folder in new[] { Path.Combine(root, "runtime"), Path.Combine(checker, "checker"), Path.Combine(checker, "guide") })
            if (Directory.Exists(folder)) Directory.Delete(folder, true);
        foreach (var file in new[] { "check.py", "README.txt", "PROMPT.txt" }) if (Directory.Exists(checker)) File.Delete(Path.Combine(checker, file));
    }
}
