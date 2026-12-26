# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Apply the protocol to individual requests.

The modules here define the engine interface, handle settings and model downloads, check requested
features, and run streaming sessions. They also help callers report validation failures without
echoing input values. Applications can import :class:`StandardASR` from :mod:`standard_asr`.
Plugin authors can import :class:`EngineBase` from :mod:`standard_asr.engine`.
"""
