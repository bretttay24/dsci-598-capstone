# Step 2. Connect Visual Studio Code to the Pod

Visual Studio Code (VS Code) can open a folder on another computer and work with it as if the files were on your laptop. It does this over Secure Shell (SSH), which is a secure way to log in to another computer and run commands on it. After this step, every file you see and every command you run in that VS Code window lives on the Runpod pod.

[Back to the guide overview](README.md)

## 1. Install the Remote - SSH Extension

Remote - SSH is a free extension from Microsoft. It lets VS Code use any remote machine with an SSH server as your development environment [1].

1. In VS Code, open the Extensions view with Ctrl+Shift+X.
2. Search for **Remote - SSH**.
3. Install the one published by Microsoft.

<img src="images/remote-ssh-terminal.png" alt="The Remote - SSH extension by Microsoft in the VS Code Extensions view" width="750">

## 2. Find the Pod's Connection Command

In the Runpod console, open **Pods**, click your pod, and select the **Connect** tab. You will see two SSH options. The second one uses Transmission Control Protocol (TCP), which is the standard way two computers open a direct connection over the internet.

<img src="images/SSJ-over-TCP.png" alt="Runpod Connect tab showing the basic SSH command and the SSH over exposed TCP command" width="550">

| Option | How it connects | Works with VS Code |
| --- | --- | --- |
| SSH | Through a Runpod proxy server at `ssh.runpod.io` | No |
| SSH over exposed TCP | Straight to the pod's own address and port | Yes |

The basic **SSH** option sends your connection through Runpod's own servers first. It is fine for typing commands, but it does not support file transfer tools such as Secure Copy Protocol (SCP) and SSH File Transfer Protocol (SFTP) [2]. When I tried it in VS Code, the connection failed with the error `Your SSH client doesn't support PTY`.

**SSH over exposed TCP** connects directly to the pod [2]. "Exposed" means Runpod opened a network port on the pod so you can reach it from outside. A port is a numbered entry point on a computer. This direct connection supports file transfers [2], and it is the one VS Code needs.

Here is what each part of the exposed TCP command means.

```text
ssh root@216.81.245.124 -p 15466 -i ~/.ssh/id_ed25519
```

| Part | Meaning |
| --- | --- |
| `ssh` | The program that opens the connection |
| `root` | The user name you log in as on the pod |
| `216.81.245.124` | The pod's Internet Protocol (IP) address, which is its address on the internet |
| `-p 15466` | The port number to connect to |
| `-i ~/.ssh/id_ed25519` | The private key file that proves who you are |

> [!NOTE]
> Your IP address and port will be different. They can also change when a pod is stopped and started again, so always copy the current command from the **Connect** tab.

## 3. Add the Pod as an SSH Host

1. Press Ctrl+Shift+P to open the Command Palette.
2. Type `Remote-SSH: Connect to Host...` and select it.

<img src="images/cntrl_shift_p_connect_to_host.png" alt="VS Code Command Palette with Remote-SSH Connect to Host selected" width="600">

3. Select **+ Add New SSH Host...**.
4. Paste the **SSH over exposed TCP** command and press Enter (This value is found in the Pods' Connect tab as seen above in Step 2).
5. When VS Code asks which SSH configuration file to update, pick the one in your user folder, such as `C:\Users\<you>\.ssh\config`. VS Code saves the pod's address there so you can reconnect later.
6. Click **Connect** in the pop-up that appears.
7. If VS Code asks for the platform, choose **Linux**.
8. The first time you connect, VS Code asks whether you trust the new machine. Choose **Continue**.

A new VS Code window opens. The bottom-left corner shows `SSH:` followed by the pod's IP address. That label tells you the window is connected to the pod.


## 4. Open the Workspace Folder

Right after connecting, the Explorer panel on the left says **No Folder Opened**. VS Code is connected, but it does not know which folder to show yet.

1. Click **Open Folder** in the Explorer panel, or use **File > Open Folder**.
2. A text box appears at the top center of VS Code. Delete what is there and type `/workspace`.
3. Press Enter or click **OK**.

The window reloads and the Explorer panel now shows the pod's `/workspace` folder. This is where the project files go. The next time you connect, the VS Code welcome page lists `workspace [SSH: ...]` under **Recent**, and one click opens it.

> [!NOTE]
> The text box at the top is VS Code's own folder picker for the pod. If a normal Windows folder window opens instead, you are in your local VS Code window, not the one connected to the pod.

## 5. Open a Terminal on the Pod

Choose **Terminal > New Terminal**. The terminal runs on the pod, not on your laptop. The prompt looks like this.

```text
root@cde8d4f47c00:/workspace#
```

- `root` is the user name.
- `cde8d4f47c00` is the pod's internal name.
- `/workspace` is the folder you are in.

Every command in the next step runs in this terminal.

## Next Step

[Step 3. Set Up the Pod and Run a Smoke Test](03-setup-and-smoke-test.md)

## References

[1] Microsoft. (n.d.). *Remote - SSH* [Visual Studio Code extension]. Visual Studio Marketplace. https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-ssh

[2] Runpod. (n.d.). *Connect to a Pod with SSH*. Runpod Documentation. https://docs.runpod.io/pods/configuration/use-ssh
