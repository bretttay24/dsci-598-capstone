# Step 1. Create the Runpod Pod

A pod is a computer you rent from Runpod. It comes with a graphics processing unit (GPU) attached. In this project the pod trains the OpenAI Privacy Filter (OPF) model. This page covers three things you do before you connect to it.

- Make a Secure Shell (SSH) key
- Add the key to your Runpod account
- Choose a GPU and deploy the pod

[Back to the guide overview](README.md)

## 1. Make an SSH Key

SSH is a secure way to log in to another computer over the internet and run commands on it. An SSH key is a pair of files that proves who you are, so you never type a password.

- The **private key** stays on your computer. Never share it.
- The **public key** ends in `.pub`. This is the one you give to Runpod.

Open **PowerShell** from the Windows Start menu and check whether you already have a key.

```powershell
cat ~/.ssh/id_ed25519.pub
```

If it prints a line that starts with `ssh-ed25519`, you already have a key. If it says the file does not exist, create one and press Enter at every prompt.

```powershell
ssh-keygen -t ed25519 -C "runpod"
```

Then copy the public key to your clipboard.

```powershell
Get-Content $env:USERPROFILE\.ssh\id_ed25519.pub | Set-Clipboard
```

> [!NOTE]
> I normally run Visual Studio Code (VS Code) connected to Windows Subsystem for Linux (WSL). The VS Code Remote - SSH extension still connects from Windows, not from WSL. That means the key VS Code uses must live in your Windows user folder at `C:\Users\<you>\.ssh`. A key made inside WSL works for terminal commands you run in WSL, but not for the VS Code connection. I added both keys to Runpod.

## 2. Add the Public Key to Runpod

1. In the Runpod console, open your account **Settings**.
2. Find **SSH Public Keys** and click **Add SSH Key**.
3. Paste the key with Ctrl+V and save.

Runpod uses the public keys in your account settings to let you into your pods [1]. The pasted text must be one line that starts with `ssh-ed25519`. Do not paste the `SHA256` fingerprint line that `ssh-keygen` prints.

> [!IMPORTANT]
> Add your key **before** you deploy the pod. On my first try I added the key after the pod was already running. VS Code then asked for a password that does not exist. Deploying a new pod after the key was saved fixed it.

## 3. Choose a GPU

Fine-tuning OPF changes every weight in the model, so the GPU needs room for the model and its training data at the same time. I looked for a card with at least 50 gigabytes (GB) of GPU memory.

| GPU | GPU memory | What happened |
| --- | --- | --- |
| A100 SXM | 80 GB | Worked on the first try. I used this one for training. |

Some lessons from picking a GPU.

- Availability changes from minute to minute. If a card says **Out of capacity**, check again later or pick another one.


## 4. Deploy the Pod

On the **Pods** page, click **Deploy**, choose your GPU, and pick an official Runpod PyTorch template. Official Runpod PyTorch templates support SSH over exposed Transmission Control Protocol (TCP), which is the connection type VS Code needs [2]. [Step 2](02-connect-vscode.md) explains what that means.

These are the settings I used.

| Setting | Value |
| --- | --- |
| GPU | 1 x A100 SXM, 80 GB |
| Cloud type | Secure cloud |
| Location | US-KS-2 |
| Container image | `runpod/pytorch:2.1.0-cu1320-torch2130-ubuntu2404` |
| Container disk | 50 GB |
| Persistent volume | None |
| Cost | $2.19 per hour for the GPU, plus less than a cent per hour for the disk |

<img src="images/pod-details.png" alt="Runpod pod details page showing location US-KS-2, Secure cloud, pricing of 2.20 dollars per hour, and the PyTorch container image" width="450">

### What "No Volume" Means

Runpod gives every pod a **container disk**. This is the pod's main hard drive. It is cleared when the pod stops [3].

You can also attach a **volume**, which keeps files after the pod stops [3]. I did not use one, for two reasons.

- When I attached a network volume, the list of available GPUs got much shorter.
- A network volume is billed every month until you delete it.

**Without a volume, the workflow has to happen in one sitting. Upload the data, train, download the results, and only then stop the pod.**

> [!WARNING]
> Stopping or terminating a pod with no volume erases everything on it. Always download your trained model before you stop the pod.

## Next Step

[Step 2. Connect VS Code to the Pod](02-connect-vscode.md)

## References

[1] Runpod. (n.d.-a). *Connect to a Pod with SSH*. Runpod Documentation. https://docs.runpod.io/pods/configuration/use-ssh

[2] Runpod. (n.d.-b). *Connect to a Pod with VSCode or Cursor*. Runpod Documentation. https://docs.runpod.io/pods/configuration/connect-to-ide

[3] Runpod. (n.d.-c). *Storage options*. Runpod Documentation. https://docs.runpod.io/pods/storage/types
