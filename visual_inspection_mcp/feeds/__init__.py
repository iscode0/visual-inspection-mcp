"""Feeds: timestamped data brought into the tool from outside, so the analyses that work on captures work
on it too, on one clock.

A feed is a named stream of samples of one kind (frames, audio, events or values), kept in the capture
store like any capture: it has a capture_id, lives ten minutes after its last use unless kept, and its
samples survive a server restart. It comes in over one of three transports: a file, an FFmpeg input
(cameras, capture cards, streams, test sources) or a loopback endpoint (TCP JSON lines and HTTP POST on
127.0.0.1, one random token per feed). Every sample is placed on the tool's wall clock (clock.py), with a
stated error, so a feed lines up with recordings and screenshots.

    store.py      the Feed record, its limits, the sample protocol and the feed tool's actions
    clock.py      sender and arrival clocks: sync fits, the arrival envelope, jitter
    endpoint.py   the loopback listeners (TCP JSON lines and HTTP POST on one port)
    sources.py    file and FFmpeg inputs
    compare.py    compare_feeds: two streams on the shared clock, as a residual series and its summary
"""
