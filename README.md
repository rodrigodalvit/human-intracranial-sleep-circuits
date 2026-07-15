# Human Intracranial Sleep-Circuit Analysis

This repository documents analysis workflows for ongoing human intracranial sleep-circuit research involving claustrum, pulvinar/thalamus, cortical sleep events, and single-unit neuronal activity.

The project focuses on how deep-brain and cortical circuits coordinate sleep-related events during natural human sleep, including slow waves, K-complexes, spindles, ripples, and neuronal burst activity.

## Overview

Sleep is organized by coordinated neural events that occur across cortical and subcortical brain regions. Many of these events, such as slow waves, K-complexes, spindles, and ripples, are traditionally studied using scalp EEG or cortical recordings. However, less is known about how deep-brain structures such as the claustrum, pulvinar, and thalamus participate in these rhythms in humans.

This repository organizes computational workflows developed to analyze rare human intracranial electrophysiology data during natural sleep. The analyses combine macroelectrode recordings, microelectrode recordings, single-unit activity, anatomical localization, sleep-event detection, neuronal burst detection, and time-resolved macro–micro alignment.

## Research goals

The main goals of this project are to:

- detect and characterize sleep events in human intracranial recordings;
- study slow waves, K-complexes, spindles, ripples, and related sleep rhythms;
- analyze single-unit firing and neuronal burst activity during sleep;
- align macro-level sleep events with micro-level neuronal responses;
- compare activity across claustrum, pulvinar/thalamus, cortex, hippocampus, amygdala, and related regions when available;
- test whether deep-brain structures participate in coordinating human sleep oscillations;
- develop reproducible workflows for macro–micro sleep-event analysis.

## Current research direction

The current research direction focuses on claustrum–pulvinar–thalamocortical sleep-circuit mechanisms.

The central question is:

> How do deep-brain and cortical circuits coordinate sleep-related events during natural human sleep, and how might these dynamics support memory consolidation and emotional regulation?

This work builds on human intracranial single-neuron research and extends it toward sleep-state analyses involving slow waves, K-complexes, spindles, ripples, and neuronal burst activity.

## Analysis modules

The repository is organized around the following analysis modules.

### 1. Sleep-event detection

Code for detecting and organizing sleep events, including:

- slow waves;
- K-complexes;
- spindles;
- ripples;
- event timing and duration;
- event-centered data extraction.

Folder:

```text
code/sleep_event_detection/
