# Code signing policy

**Status:** releases are not signed yet. [SignPath Foundation](https://signpath.org/), which signs open source programs
for free, has accepted the project; the signing is being set up. A release that is signed says so
in its notes.

When releases are signed: free code signing provided by [SignPath.io](https://about.signpath.io/), certificate by
[SignPath Foundation](https://signpath.org/).

## What is signed

The programs of the Windows package that this repository's source makes: `tslang.exe`, `tsbindgen.exe` and
`TypeScriptRuntime.dll`. All have the product name `tslang` and the release's tag as their product version.

Not signed by this project:

- `gc.dll` (the Boehm collector) and `wasm-ld.exe` (LLVM), which are other projects' programs;
- the default library's DLLs, which are built from the
  [Default Library repository](https://github.com/ASDAlexander77/TypeScriptCompilerDefaultLib);
- the zip and the Linux packages, which have no such signature.

Signed programs are built from the tagged commit by [GitHub Actions](../.github/workflows/create-release.yml), on
GitHub's machines.

## Roles

| Role | Who |
| --- | --- |
| Committers and reviewers | [ASDAlexander77](https://github.com/ASDAlexander77) |
| Approvers | [ASDAlexander77](https://github.com/ASDAlexander77) |

A committer reviews every pull request of anyone else before it is merged. An approver approves each release's signing
by hand.

## Privacy

This program will not transfer any information to other networked systems unless specifically requested by the user or
the person installing or operating it. `tslang --install-default-lib` downloads the default library's source from GitHub
with `git`. A program compiled or run with tslang does what its own source says.

## Installing and removing

The package is a zip: unpack it to a folder, and delete that folder to remove it. It changes no system settings. Running
a program with the JIT writes its cache to a `__jit` folder ([JIT cache](running.md#jit-cache)), which can be deleted
at any time.

## Checking a signature

In PowerShell, for a signed release, `Status` is `Valid` and the signer is SignPath Foundation:

```powershell
Get-AuthenticodeSignature .\tslang.exe | Format-List Status, SignerCertificate
```

Report a signed program that should not have been signed as a
[GitHub issue](https://github.com/ASDAlexander77/TypeScriptCompiler/issues).

## Turning it on

For the maintainer. First the test certificate, which Windows does not trust and no release is signed with:

1. In SignPath, create the project with this repository's address, and paste
   [artifact-configuration.xml](../scripts/signpath/artifact-configuration.xml) into its artifact configuration.
2. Under *Trusted Build Systems* add the predefined *GitHub.com*, and link it to the project.
3. Make the CI user a submitter of the project's signing policies, and create an API token for that user.
4. In this repository's *Settings, Secrets and variables, Actions*, add the token as the secret `SIGNPATH_API_TOKEN`, and
   the variables `SIGNPATH_ORGANIZATION_ID`, `SIGNPATH_PROJECT_SLUG` and `SIGNPATH_SIGNING_POLICY_SLUG` (the policy for
   releases). These alone sign no release.
5. Start [Try code signing](../.github/workflows/test-signing.yml) by hand in *Actions*, with the test policy's slug. It
   signs the programs of a published release again and releases nothing.

Then, once SignPath has reviewed the setup and added the production certificate:

6. Set the variable `SIGNPATH_SIGN_RELEASES` to `true`.
7. Push a release's tag. The job *Sign Windows programs* waits up to 5 hours for the approval in SignPath: approve when
   the run's tests have passed. The Windows package is added to the draft release after that. A program whose signature
   Windows does not trust fails the job, so do not do this with the test certificate.
8. Change the status at the top of this page.

With `SIGNPATH_SIGN_RELEASES` set to `true`, the Windows package is always built on GitHub's machine, not on a
self-hosted one: SignPath signs nothing else for an open source project. Without it a release is made as before,
unsigned.
