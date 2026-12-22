#ifdef VORK_DIST_AVFORMAT_MAJOR
_Static_assert(LIBAVFORMAT_VERSION_MAJOR == VORK_DIST_AVFORMAT_MAJOR, "unexpected release FFmpeg headers");
#endif

#ifdef __APPLE__
// Stable Homebrew opt links survive patch upgrades, including versioned kegs.
static void *open_avformat(void) {
#define AV_DYLIB "/libavformat." STR(LIBAVFORMAT_VERSION_MAJOR) ".dylib"
#ifdef VORK_DIST_AVFORMAT_MAJOR
  return dlopen("@executable_path/vork-media" AV_DYLIB, RTLD_NOW | RTLD_LOCAL);
#else
#ifdef VORK_LOCAL_AV_LIBDIR
  void *local = dlopen(VORK_LOCAL_AV_LIBDIR AV_DYLIB, RTLD_NOW | RTLD_LOCAL);
  if (local) return local;
#endif
  const char *prefixes[] = {"/opt/homebrew", "/usr/local"};
  for (unsigned i = 0; i < sizeof(prefixes) / sizeof(prefixes[0]); ++i) {
    char versioned[96];
    // libavformat 60..63 corresponds to Homebrew ffmpeg@6..9.
    snprintf(versioned, sizeof(versioned), "%s/opt/ffmpeg@%d/lib" AV_DYLIB,
             prefixes[i], LIBAVFORMAT_VERSION_MAJOR - 54);
    char current[96], linked[96];
    snprintf(current, sizeof(current), "%s/opt/ffmpeg/lib" AV_DYLIB, prefixes[i]);
    snprintf(linked, sizeof(linked), "%s/lib" AV_DYLIB, prefixes[i]);
    const char *paths[] = {current, versioned, linked};
    for (unsigned j = 0; j < sizeof(paths) / sizeof(paths[0]); ++j) {
      void *lib = dlopen(paths[j], RTLD_NOW | RTLD_LOCAL);
      if (lib) return lib;
    }
  }
  return NULL;
#endif
}
#else
static void *open_avformat(void) {
#ifdef VORK_DIST_AVFORMAT_MAJOR
  return dlopen("$ORIGIN/vork-media/libavformat.so." STR(LIBAVFORMAT_VERSION_MAJOR), RTLD_NOW | RTLD_LOCAL);
#else
  return dlopen("libavformat.so." STR(LIBAVFORMAT_VERSION_MAJOR), RTLD_NOW | RTLD_LOCAL);
#endif
}
#endif
