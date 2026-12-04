"""Image -> stroke extraction.

loading      read, frame crop, graphic/photo routing, board scale
graphic      flat logos and seals -> outlines + centrelines
photo        photographs -> ridge centrelines + colour edges
vectorize    skeleton graph -> single-stroke polylines, smoothing
postprocess  marker-width dedupe, ink budget, loop-safe simplification
"""
