def get_segments(pkg: str) -> list[str]:
    p = pkg.lower()
    for char in ('/', '.'):
        p = p.replace(char, ' ')
    return [s for s in p.split() if s]


def segment_match(proj_pkgs: str | list, package_uris) -> bool:
        count = 0

        if isinstance(proj_pkgs, str):
            proj_pkgs = [proj_pkgs]

        if not package_uris:
            return False
        
        for pkg_url in package_uris:
            ref_segs = get_segments(pkg_url)
            if not ref_segs:
                return False
            for proj_pkg in proj_pkgs:
                proj_segs = get_segments(proj_pkg)
                if not proj_segs:
                    continue
                min_len = min(len(ref_segs), len(proj_segs))
                if ref_segs[:min_len] == proj_segs[:min_len]:
                    return True
            return False