"""F-split: sort the data file list, so the train/test split does not depend on the operating system's file
order. Windows already returns this order (test = real_65, 66, 67, 7, 8, 9), so on Windows this changes nothing."""


def patch_env(src):
    a = "                    self.repodirext.append(os.path.join(subdir, file))\n"
    assert src.count(a) == 1, src.count(a)
    return src.replace(a, a + "        self.repodirext.sort()   # FIX F-split\n")
