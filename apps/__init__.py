"""Streamlit views (thin UI layer over the UI-agnostic core in ``ops_pred``).

A package so the multipage home (``app.py`` -> ``pages/``) can import each case's
``render()`` without re-executing it: ``from apps.case_a import render``.
"""
