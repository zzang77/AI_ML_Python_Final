using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using UnityEngine;

/// <summary>
/// One motion clip read from a BlazePose CSV file.
///
/// File format (same as the course project's BlazePoseDataFile.ImportCSVData):
///   header line, then rows  frame,landmark,x,y,z,visibility   (33 rows per frame)
/// Positions are kept in CSV coordinates (y up, metres). The conversion to Unity
/// coordinates (-x, y, -z) happens later inside BlazeDataExtraction.UpdateBlazePose.
///
/// BlazePoseDataFile.ImportCSVData could not be called directly because it only
/// reads from a private file list that is filled by an Inspector folder dialog,
/// so its parsing + 5-frame smoothing is replicated here.
/// </summary>
public class FinalMotionClip
{
    public const int JointCount = 33;

    public string name;          // file name without extension, e.g. "deadlift_05"
    public string path;
    public Vector3[][] frames;   // [frame][33]

    public int FrameCount { get { return frames == null ? 0 : frames.Length; } }

    public static FinalMotionClip Load(string csvPath, bool smooth = true)
    {
        CultureInfo inv = CultureInfo.InvariantCulture;
        string[] lines = File.ReadAllLines(csvPath);
        var byFrame = new SortedDictionary<int, Vector3[]>();

        for (int i = 1; i < lines.Length; i++) // line 0 = header
        {
            string line = lines[i].Trim();
            if (line.Length == 0) continue;
            string[] v = line.Split(',');
            if (v.Length < 6) continue;

            int frame = int.Parse(v[0], inv);
            int landmark = int.Parse(v[1], inv);
            if (landmark < 0 || landmark >= JointCount) continue;

            Vector3[] joints;
            if (!byFrame.TryGetValue(frame, out joints))
            {
                joints = new Vector3[JointCount];
                byFrame[frame] = joints;
            }
            joints[landmark] = new Vector3(
                float.Parse(v[2], inv), float.Parse(v[3], inv), float.Parse(v[4], inv));
        }

        if (byFrame.Count == 0)
            throw new Exception("No motion rows found in " + csvPath);

        // Frames are stored in ascending frame order (0..N-1).
        var clip = new FinalMotionClip();
        clip.name = Path.GetFileNameWithoutExtension(csvPath);
        clip.path = csvPath;
        clip.frames = new Vector3[byFrame.Count][];
        int k = 0;
        foreach (var kv in byFrame) clip.frames[k++] = kv.Value;

        if (smooth) clip.SmoothLikeCourseCode();
        return clip;
    }

    /// <summary>
    /// Same 5-frame moving average as BlazePoseDataFile.ImportCSVData. Like the
    /// original it runs in place, so frames k-2 and k-1 are already smoothed when
    /// frame k is averaged.
    /// </summary>
    void SmoothLikeCourseCode()
    {
        int n = frames.Length;
        for (int key = 0; key < n; key++)
        {
            for (int j = 0; j < JointCount; j++)
            {
                Vector3 avg = Vector3.zero;
                int count = 0;
                for (int f = Mathf.Max(0, key - 2); f <= Mathf.Min(n - 1, key + 2); f++)
                {
                    avg += frames[f][j];
                    count++;
                }
                frames[key][j] = avg / count;
            }
        }
    }

    /// <summary>Median over the clip of (hip-knee + knee-ankle), averaged over both legs.</summary>
    public float MedianLegLength()
    {
        var lens = new List<float>(FrameCount);
        for (int f = 0; f < FrameCount; f++)
        {
            Vector3[] p = frames[f];
            float l = Vector3.Distance(p[23], p[25]) + Vector3.Distance(p[25], p[27]);
            float r = Vector3.Distance(p[24], p[26]) + Vector3.Distance(p[26], p[28]);
            lens.Add(0.5f * (l + r));
        }
        lens.Sort();
        return lens[lens.Count / 2];
    }

    /// <summary>All motion CSVs of a folder (files ending with _pred.csv are label files, not motions).</summary>
    public static List<string> FindMotionFiles(string folder)
    {
        var result = new List<string>();
        if (!Directory.Exists(folder)) return result;
        foreach (string f in Directory.GetFiles(folder, "*.csv"))
        {
            if (f.EndsWith("_pred.csv", StringComparison.OrdinalIgnoreCase)) continue;
            result.Add(f);
        }
        result.Sort((a, b) => string.CompareOrdinal(Path.GetFileName(a), Path.GetFileName(b)));
        return result;
    }

    /// <summary>Path of the optional label file that belongs to a motion file: name.csv -> name_pred.csv</summary>
    public static string PredPathFor(string motionCsvPath)
    {
        string dir = Path.GetDirectoryName(motionCsvPath);
        string stem = Path.GetFileNameWithoutExtension(motionCsvPath);
        return Path.Combine(dir, stem + "_pred.csv");
    }
}

/// <summary>
/// Optional per-frame classifier output for a clip:
///   frame,pred,p_deadlift,p_lunge,p_squat_clean,truth
/// Every column that starts with "p_" is treated as one class probability.
/// </summary>
public class FinalPredTrack
{
    public string[] classNames = new string[0];   // e.g. deadlift, lunge, squat_clean
    readonly Dictionary<int, Row> rows = new Dictionary<int, Row>();

    public class Row
    {
        public string pred;
        public string truth;
        public float[] probs;
    }

    public int Count { get { return rows.Count; } }

    public Row Get(int frame)
    {
        Row r;
        return rows.TryGetValue(frame, out r) ? r : null;
    }

    public static FinalPredTrack Load(string csvPath)
    {
        CultureInfo inv = CultureInfo.InvariantCulture;
        string[] lines = File.ReadAllLines(csvPath);
        if (lines.Length < 2) return null;

        string[] header = lines[0].Trim().Split(',');
        int cFrame = -1, cPred = -1, cTruth = -1;
        var probCols = new List<int>();
        var names = new List<string>();
        for (int c = 0; c < header.Length; c++)
        {
            string h = header[c].Trim().Trim('\uFEFF');
            if (h == "frame") cFrame = c;
            else if (h == "pred") cPred = c;
            else if (h == "truth") cTruth = c;
            else if (h.StartsWith("p_")) { probCols.Add(c); names.Add(h.Substring(2)); }
        }

        var track = new FinalPredTrack();
        track.classNames = names.ToArray();
        int rowIndex = 0;
        for (int i = 1; i < lines.Length; i++)
        {
            string line = lines[i].Trim();
            if (line.Length == 0) continue;
            string[] v = line.Split(',');

            var row = new Row();
            row.pred = (cPred >= 0 && cPred < v.Length) ? v[cPred].Trim() : "";
            row.truth = (cTruth >= 0 && cTruth < v.Length) ? v[cTruth].Trim() : "";
            row.probs = new float[probCols.Count];
            for (int p = 0; p < probCols.Count; p++)
            {
                float val = 0f;
                if (probCols[p] < v.Length) float.TryParse(v[probCols[p]], NumberStyles.Float, inv, out val);
                row.probs[p] = val;
            }

            int frame = rowIndex;
            if (cFrame >= 0 && cFrame < v.Length) int.TryParse(v[cFrame], NumberStyles.Integer, inv, out frame);
            track.rows[frame] = row;
            rowIndex++;
        }
        return track;
    }
}
