using System.Globalization;
using System.Text.Json;
using Realms;

static string? TryGetString(IRealmObjectBase obj, string prop)
{
    try
    {
        var rv = obj.DynamicApi.Get<RealmValue>(prop);
        return rv.Type == RealmValueType.String ? rv.AsString() : null;
    }
    catch
    {
        return null;
    }
}

static bool TryGetBool(IRealmObjectBase obj, string prop, bool fallback = false)
{
    try
    {
        var rv = obj.DynamicApi.Get<RealmValue>(prop);
        return rv.Type == RealmValueType.Bool ? rv.AsBool() : fallback;
    }
    catch
    {
        return fallback;
    }
}

static int TryGetInt(IRealmObjectBase obj, string prop, int fallback = 0)
{
    try
    {
        var rv = obj.DynamicApi.Get<RealmValue>(prop);
        return rv.Type == RealmValueType.Int ? (int)rv.AsInt64() : fallback;
    }
    catch
    {
        return fallback;
    }
}

static double TryGetDouble(IRealmObjectBase obj, string prop, double fallback = 0.0)
{
    try
    {
        var rv = obj.DynamicApi.Get<RealmValue>(prop);
        return rv.Type switch
        {
            RealmValueType.Double => rv.AsDouble(),
            RealmValueType.Float => rv.AsFloat(),
            RealmValueType.Int => rv.AsInt64(),
            _ => fallback
        };
    }
    catch
    {
        return fallback;
    }
}

static string TryGetGuidOrId(IRealmObjectBase obj, string prop)
{
    try
    {
        var rv = obj.DynamicApi.Get<RealmValue>(prop);
        if (rv.Type == RealmValueType.Guid) return rv.AsGuid().ToString();
        if (rv.Type == RealmValueType.ObjectId) return rv.AsObjectId().ToString();
        if (rv.Type == RealmValueType.Int) return rv.AsInt64().ToString(CultureInfo.InvariantCulture);
        if (rv.Type == RealmValueType.String) return rv.AsString();
    }
    catch
    {
    }
    return string.Empty;
}

static IRealmObjectBase? TryGetObject(IRealmObjectBase obj, string prop)
{
    try
    {
        var rv = obj.DynamicApi.Get<RealmValue>(prop);
        return rv.Type == RealmValueType.Object ? rv.AsIRealmObject() : null;
    }
    catch
    {
        return null;
    }
}

static string StatusName(int statusInt) => statusInt switch
{
    -4 => "locally_modified",
    -3 => "unsubmitted",
    -2 => "graveyard",
    -1 => "wip",
    0 => "pending",
    1 => "ranked",
    2 => "approved",
    3 => "qualified",
    4 => "loved",
    _ => $"unknown_{statusInt}"
};

static string NormalizePathKey(string p) => p.Replace('\\', '/').Trim().ToLowerInvariant();

static string HashToRelPath(string hash)
{
    if (string.IsNullOrEmpty(hash) || hash.Length < 2) return string.Empty;
    return Path.Combine(hash[..1], hash[..2], hash);
}

var lazerDir = @"F:\osufile";
string? outJson = null;
string? tempDir = null;
int keycountFilter = 4;
bool statsOnly = false;
bool dumpSchema = false;

for (int i = 0; i < args.Length; i++)
{
    switch (args[i])
    {
        case "--lazer-dir" when i + 1 < args.Length:
            lazerDir = args[++i];
            break;
        case "--out-json" when i + 1 < args.Length:
            outJson = args[++i];
            break;
        case "--temp-dir" when i + 1 < args.Length:
            tempDir = args[++i];
            break;
        case "--keycount" when i + 1 < args.Length:
            keycountFilter = int.Parse(args[++i], CultureInfo.InvariantCulture);
            break;
        case "--stats-only":
            statsOnly = true;
            break;
        case "--dump-schema":
            dumpSchema = true;
            break;
    }
}

var sourceRealm = Path.Combine(lazerDir, "client.realm");
if (!File.Exists(sourceRealm))
{
    Console.Error.WriteLine($"client.realm not found at: {sourceRealm}");
    return 1;
}

var effectiveTempDir = string.IsNullOrWhiteSpace(tempDir) ? Path.GetTempPath() : tempDir;
Directory.CreateDirectory(effectiveTempDir);
var tempCopy = Path.Combine(effectiveTempDir, $"lazer_ro_{Guid.NewGuid():N}.realm");
File.Copy(sourceRealm, tempCopy, overwrite: true);

try
{
    var config = new RealmConfiguration(tempCopy)
    {
        IsReadOnly = true,
        IsDynamic = true,
    };

    using var realm = Realm.GetInstance(config);

    if (dumpSchema)
    {
        foreach (var table in realm.Schema.OrderBy(s => s.Name))
        {
            var props = string.Join(", ", table.Select(p => $"{p.Name}:{p.Type}"));
            Console.WriteLine($"[Schema] {table.Name}: {props}");
        }
        if (statsOnly && string.IsNullOrEmpty(outJson))
            return 0;
    }

    var filesDir = Path.Combine(lazerDir, "files");
    int totalSets = 0;
    int totalBeatmaps = 0;
    int totalMania = 0;
    int missingFiles = 0;

    var maniaByKeycount = new SortedDictionary<int, int>();
    var targetByStatus = new Dictionary<string, int>();
    var targetBySrBucket = new Dictionary<string, int>
    {
        ["<2"] = 0, ["2-3"] = 0, ["3-4"] = 0, ["4-5"] = 0,
        ["5-6"] = 0, ["6-7"] = 0, ["7-8"] = 0, ["8+"] = 0
    };
    var uniqueAudioDurSec = new Dictionary<string, double>(StringComparer.OrdinalIgnoreCase);
    var catalog = new List<Dictionary<string, object?>>();

    foreach (var bset in realm.DynamicApi.All("BeatmapSet"))
    {
        if (TryGetBool(bset, "DeletePending", false))
            continue;

        totalSets++;
        var setId = TryGetGuidOrId(bset, "ID");
        var setOnlineId = TryGetInt(bset, "OnlineID", -1);
        var setStatusInt = TryGetInt(bset, "Status", -2);

        // Build case-insensitive filename -> sha256 hash lookup
        var fileMap = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        var filesList = bset.DynamicApi.GetList<IRealmObjectBase>("Files");
        foreach (var fUsage in filesList)
        {
            var fname = TryGetString(fUsage, "Filename");
            var fObj = TryGetObject(fUsage, "File");
            var fHash = fObj is not null ? TryGetString(fObj, "Hash") : null;
            if (!string.IsNullOrEmpty(fname) && !string.IsNullOrEmpty(fHash))
            {
                fileMap[NormalizePathKey(fname)] = fHash;
            }
        }

        var beatmaps = bset.DynamicApi.GetList<IRealmObjectBase>("Beatmaps");
        foreach (var bm in beatmaps)
        {
            totalBeatmaps++;
            if (TryGetBool(bm, "Hidden", false))
                continue;
            var ruleset = TryGetObject(bm, "Ruleset");
            var rulesetShort = ruleset is not null ? TryGetString(ruleset, "ShortName") : null;
            var rulesetOnlineId = ruleset is not null ? TryGetInt(ruleset, "OnlineID", -1) : -1;
            if (!string.Equals(rulesetShort, "mania", StringComparison.OrdinalIgnoreCase) && rulesetOnlineId != 3)
                continue;

            totalMania++;
            var diff = TryGetObject(bm, "Difficulty");
            var cs = diff is not null ? TryGetDouble(diff, "CircleSize", 4.0) : 4.0;
            int kc = Math.Max(1, (int)Math.Round(cs));
            maniaByKeycount[kc] = maniaByKeycount.GetValueOrDefault(kc) + 1;

            if (keycountFilter > 0 && kc != keycountFilter)
                continue;

            var meta = TryGetObject(bm, "Metadata");
            var audioFile = meta is not null ? TryGetString(meta, "AudioFile") : null;
            var title = meta is not null ? TryGetString(meta, "Title") : null;
            var artist = meta is not null ? TryGetString(meta, "Artist") : null;
            var authorObj = meta is not null ? TryGetObject(meta, "Author") : null;
            var creator = authorObj is not null ? TryGetString(authorObj, "Username") : null;

            var osuHash = TryGetString(bm, "Hash") ?? string.Empty;
            string? audioHash = null;
            if (!string.IsNullOrEmpty(audioFile))
            {
                fileMap.TryGetValue(NormalizePathKey(audioFile), out audioHash);
            }
            audioHash ??= string.Empty;

            var osuRel = HashToRelPath(osuHash);
            var audioRel = HashToRelPath(audioHash);
            bool osuExists = !string.IsNullOrEmpty(osuRel) && File.Exists(Path.Combine(filesDir, osuRel));
            bool audioExists = !string.IsNullOrEmpty(audioRel) && File.Exists(Path.Combine(filesDir, audioRel));
            bool filesExist = osuExists && audioExists;
            if (!filesExist)
                missingFiles++;

            int statusInt = TryGetInt(bm, "Status", setStatusInt);
            string status = StatusName(statusInt);
            targetByStatus[status] = targetByStatus.GetValueOrDefault(status) + 1;

            double sr = TryGetDouble(bm, "StarRating", 0.0);
            string bucket = sr switch
            {
                < 2.0 => "<2",
                < 3.0 => "2-3",
                < 4.0 => "3-4",
                < 5.0 => "4-5",
                < 6.0 => "5-6",
                < 7.0 => "6-7",
                < 8.0 => "7-8",
                _ => "8+"
            };
            targetBySrBucket[bucket]++;

            double lengthMs = TryGetDouble(bm, "Length", 0.0);
            double bpm = TryGetDouble(bm, "BPM", 120.0);
            if (filesExist && !string.IsNullOrEmpty(audioHash))
            {
                double durSec = Math.Max(0.0, lengthMs / 1000.0);
                if (!uniqueAudioDurSec.TryGetValue(audioHash, out var prev) || durSec > prev)
                    uniqueAudioDurSec[audioHash] = durSec;
            }

            if (!statsOnly && !string.IsNullOrEmpty(outJson))
            {
                catalog.Add(new Dictionary<string, object?>
                {
                    ["beatmapset_id"] = setOnlineId > 0 ? setOnlineId.ToString(CultureInfo.InvariantCulture) : setId,
                    ["beatmap_id"] = TryGetInt(bm, "OnlineID", -1) > 0
                        ? TryGetInt(bm, "OnlineID", -1).ToString(CultureInfo.InvariantCulture)
                        : TryGetGuidOrId(bm, "ID"),
                    ["status_int"] = statusInt,
                    ["status"] = status,
                    ["keycount"] = kc,
                    ["star_rating"] = Math.Round(sr, 4),
                    ["bpm"] = Math.Round(bpm, 3),
                    ["length_ms"] = Math.Round(lengthMs, 1),
                    ["artist"] = artist ?? "Unknown",
                    ["title"] = title ?? "Unknown",
                    ["version"] = TryGetString(bm, "DifficultyName") ?? $"{kc}K",
                    ["creator"] = creator ?? "Unknown",
                    ["audio_filename"] = audioFile ?? "",
                    ["osu_hash"] = osuHash,
                    ["audio_hash"] = audioHash,
                    ["osu_rel_path"] = osuRel,
                    ["audio_rel_path"] = audioRel,
                    ["files_exist"] = filesExist
                });
            }
        }
    }

    double totalAudioSec = uniqueAudioDurSec.Values.Sum();
    // 100 frames/s * 128 channels * 2 bytes (fp16) = 25,600 bytes/sec
    double estAudioFp16Gb = totalAudioSec * 25600.0 / (1024.0 * 1024.0 * 1024.0);

    var summary = new Dictionary<string, object?>
    {
        ["lazer_dir"] = lazerDir,
        ["keycount_filter"] = keycountFilter,
        ["total_beatmap_sets"] = totalSets,
        ["total_beatmaps"] = totalBeatmaps,
        ["total_native_mania"] = totalMania,
        ["mania_by_keycount"] = maniaByKeycount,
        ["target_charts_total"] = targetByStatus.Values.Sum(),
        ["target_missing_files"] = missingFiles,
        ["target_unique_songs"] = uniqueAudioDurSec.Count,
        ["target_unique_audio_hours"] = Math.Round(totalAudioSec / 3600.0, 2),
        ["est_fp16_audio_gb"] = Math.Round(estAudioFp16Gb, 2),
        ["target_by_status"] = targetByStatus.OrderByDescending(kv => kv.Value).ToDictionary(kv => kv.Key, kv => kv.Value),
        ["target_by_sr_bucket"] = targetBySrBucket
    };

    var jsonOpts = new JsonSerializerOptions { WriteIndented = true };
    if (!statsOnly && !string.IsNullOrEmpty(outJson))
    {
        var outParent = Path.GetDirectoryName(Path.GetFullPath(outJson));
        if (!string.IsNullOrEmpty(outParent))
            Directory.CreateDirectory(outParent);
        var payload = new Dictionary<string, object?>
        {
            ["summary"] = summary,
            ["charts"] = catalog
        };
        File.WriteAllText(outJson, JsonSerializer.Serialize(payload, jsonOpts));
    }

    Console.WriteLine(JsonSerializer.Serialize(summary, jsonOpts));
    return 0;
}
finally
{
    try { if (File.Exists(tempCopy)) File.Delete(tempCopy); } catch { }
}
