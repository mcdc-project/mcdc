.. _release_policy:

==========================
Release Policy and Process
==========================

MC/DC uses `Semantic Versioning <https://semver.org/>`_ as a guide for distinguishing minor and patch releases and maintains a human-readable release history in `CHANGELOG.md <https://github.com/mcdc-project/mcdc/blob/dev/CHANGELOG.md>`_.

Minor Releases
--------------

For MC/DC, a minor release primarily expands what the code can do.
Examples include an additional transport or execution capability, a new public Python API, a new command-line option, a new opt-in behavior, or a deprecation that users need time to accommodate.
A minor release may include compatible fixes and internal improvements alongside its features.

MC/DC plans one minor release in each three-month seasonal cycle.
These releases collect compatible features, improvements, and fixes that have passed the project's required review and validation.
For planning convenience, these cycles follow the Northern Hemisphere meteorological seasons: winter (Dec-Feb), spring (Mar-May), summer (Jun-Aug), and autumn/fall (Sep-Nov).

The seasonal schedule is a target rather than a reason to release unverified work.
A minor release may be delayed when additional testing, documentation, or integration work is needed; it may also be brought forward when the accumulated changes are substantial and users would benefit from earlier availability.

Patch Releases
--------------

For MC/DC, a patch release primarily restores or strengthens behavior already expected from the current stable release.
A change belongs in a patch when it corrects intended or documented behavior, prevents an installation or runtime failure, or fixes an implementation defect without asking users to adopt a new interface.
Tests, documentation corrections, refactoring, build changes, and developer tooling may accompany a patch when they support or validate the fix and do not independently expand user-facing behavior.
If a change introduces a new option, API, capability, or opt-in behavior, it should normally be held for a minor release even when developed alongside a bug fix and separated from the patch branch.
When the classification is not obvious, use the purpose and user impact of the release: capability expansion points to a minor release, while correction of existing behavior points to a patch release.

Bug fixes are not held until the next seasonal minor release.
Once a fix has passed review and the relevant validation and release checks, MC/DC publishes a patch release as soon as practical.
Every patch release must include a non-empty ``Fixed`` section in ``CHANGELOG.md`` that describes the user-visible defect corrected by the release.
Place ``Fixed`` first in a patch release entry so the reason for the release is immediately visible.
Supporting changes may also appear under other headings, but the defect that justifies the patch release must be stated under ``Fixed``.
For dependency-compatibility patches, identify the installation or runtime failure prevented and the affected dependency or version range when known.

Published versions and release notes are available from the `MC/DC releases page <https://github.com/mcdc-project/mcdc/releases>`_.

.. _release_branch_routes:

Release Branch Routes
---------------------

The upstream repository keeps three long-lived branches and one temporary release branch:

- ``main`` holds the latest stable release.
- ``dev`` collects features and improvements for the next minor release.
- ``patch`` collects fixes for the next patch release and starts from ``main``.
- ``release`` holds the candidate for the release in progress.

Contributors target ``dev`` for features and ``patch`` for fixes to the stable version.
If a fix was developed on ``dev``, transfer just the fix and its supporting changes to ``patch``.
For a minor release, include any pending patch fixes intended for that version in ``dev`` before selecting the candidate.

.. _release_checklist:

Release Checklist
-----------------

Use this checklist for every minor and patch release.
Here, ``upstream`` refers to the canonical ``mcdc-project/mcdc`` repository.

Prepare the Release
^^^^^^^^^^^^^^^^^^^

#. Confirm the intended version and scope against the release policy above.
#. Select the commit to release from ``upstream/dev`` for a minor release or ``upstream/patch`` for a patch release.
   Create ``upstream/release`` from ``upstream/main``, or fast-forward it to ``upstream/main`` if you kept it after the previous release.
   Merge the selected commit into ``upstream/release``.
   Once cut, ``release`` accepts only release preparation and fixes for this candidate.
   Development and patch work can continue on their own branches.
   Prepare the following updates on a fork branch based on ``upstream/release``.
#. Review the ``Unreleased`` section of ``CHANGELOG.md``.
   Ensure every user-visible change is included under the correct heading, remove empty headings, and add contributor attribution where appropriate.
   For a patch release, place ``Fixed`` first and confirm that it is non-empty and clearly states the defect that justifies the release.
#. Finalize the release version and date in ``CHANGELOG.md`` and the ``version`` and ``date-released`` fields of ``CITATION.cff``.
#. Review and update ``CITATION.cff``; it supplies GitHub citation guidance and Zenodo metadata.
   Validate the CFF file from the repository root with ``cffconvert --validate``.
#. Update ``docs/source/_static/switcher.json``:

   - Change the stable entry's display name to the full ``X.Y.Z (stable)`` version while retaining ``stable`` as its version identifier and URL.
   - Add the previous stable release as a historical entry, using its Read the Docs tag identifier and URL, and retain the existing historical entries in newest-to-oldest order.
   - Confirm that every listed historical version is active, built, and reachable on Read the Docs.
#. Review the release diff for user-facing behavior.
   Confirm that each affected interface or workflow is reflected in the relevant documentation and examples.
   Include deprecation notices where applicable.
#. Review the :doc:`Version Migration Notes <../user_guide/version_migration_notes>`.
   Add an entry only when upgrading requires users to take action.
   Identify the affected versions and workflows, describe the required changes, and verify the upgrade steps.
#. If the release requires a newer Python version, add that version to the ``Python Compatibility Tests`` matrix in ``.github/workflows/python_compatibility.yml`` so it is tested during integration.
#. Run targeted local checks for release-preparation changes that pull request CI does not cover.
#. Run the applicable `MC/DC-VVP campaign <https://github.com/mcdc-project/mcdc-vvp>`_ with the release candidate and the corresponding MC/DC-VVP version.
   Process the completed suites and review their convergence, reference, and comparison results for unexpected behavior.
#. Run ``python prepare_release.py`` in MC/DC-VVP to collect the processed PNG figures and GIF animations into its flat ``release/`` asset directory.
   Confirm that the prepared assets cover the documented VVP cases and that their names match the links used by the MC/DC documentation.

Integrate the Release
^^^^^^^^^^^^^^^^^^^^^

Follow these steps for both minor and patch releases:

#. Merge the release-preparation changes into ``upstream/release`` through a reviewed pull request with passing checks.
#. Manually run the ``Python Compatibility Tests`` workflow on ``upstream/release``.
   Confirm that the unit and Python/Numba regression tests pass for every Python version in the workflow matrix.
   If the candidate changes, rerun the affected checks.
#. On the publication day (UTC), manually run `Check citation metadata <https://github.com/mcdc-project/mcdc/actions/workflows/check_citation.yml>`_ on ``release`` with the planned tag (``vX.Y.Z``).
   Confirm that the check passes for the final release candidate.
#. Open a pull request from ``upstream/release`` to ``upstream/main``.
   Merge it after review and passing required PR checks.
#. Use the resulting ``upstream/main`` commit as the release base.

Publish from Main
^^^^^^^^^^^^^^^^^

If the UTC publication date or the checked metadata changes after the merge, update ``CITATION.cff`` and ``CHANGELOG.md`` as needed and repeat the citation check on ``release`` before merging the correction and tagging ``main``.

#. Create the tag and GitHub Release using the following settings:

   * **Target:** select ``main``.
   * **Release title:** use the tag exactly, including the ``v`` prefix.
   * **Previous tag:** select the previous published version, then click **Generate release notes**.
   * **Release notes:** place a brief release summary first, followed by a ``## Changelog`` section containing the associated entry from ``CHANGELOG.md``, then the generated release notes.
   * **Release label:** select **Latest**.
   * **Discussion:** check **Create a discussion for this release**.
   * **Finish:** click **Publish release** when creating the release, or **Update release** when editing an existing release.

#. Replace the assets attached to the mutable `VVP results release <https://github.com/mcdc-project/mcdc/releases/tag/vvp-dev>`_ with the contents of the prepared MC/DC-VVP ``release/`` directory.
   Update its release notes to identify the MC/DC and MC/DC-VVP versions used for the published campaign.
#. Confirm that every VVP figure and animation referenced by the documentation is available from the ``vvp-dev`` release and renders on its case page.
#. Confirm that the `Publish Python Package to PyPI <https://github.com/mcdc-project/mcdc/actions/workflows/publish-pypi.yml>`_ workflow succeeds and that the release is available from the `stable Read the Docs site <https://mcdc.readthedocs.io/en/stable/>`_.
#. Verify the Zenodo archive's version, date, authors, license, and DOI.
   Submit the record to the CARRE community (``carre``) through Zenodo and confirm inclusion; CFF does not configure community submission.
#. Smoke-test the published PyPI package in a clean environment with ``python -m pip install "mcdc==X.Y.Z"``, then run a minimal MC/DC simulation.

Return to Development
^^^^^^^^^^^^^^^^^^^^^

#. Merge the published ``upstream/main`` back into both ``upstream/dev`` and ``upstream/patch``.
   Resolve conflicts on each receiving branch and preserve any work added since the release was cut.
   On each branch, open ``## [Unreleased]`` at the top of ``CHANGELOG.md`` and link it to ``tree/dev`` on ``dev`` or ``tree/patch`` on ``patch``.
   Keep pending entries under ``Added``, ``Changed``, ``Deprecated``, ``Removed``, ``Fixed``, and ``Security`` in that order, leaving unused headings empty.
#. Delete the merged preparation branch in your fork.
   Optionally delete ``upstream/release`` once the release is complete.
