def parse(raw):
    # Returns None on an empty string instead of raising, which the caller does not expect.
    return raw.split(",") if raw else None
