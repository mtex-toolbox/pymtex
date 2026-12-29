# # Installing MTEX for Python
#
# MATLAB comes as one program: the language, the editor, the command window and the figure
# windows are installed together. In Python these are separate pieces, and this page
# installs them one after the other:
#
# 1. **Python**, the language that runs your scripts,
# 2. an **editor**, in which you write and run them, playing the part of the MATLAB desktop,
# 3. **MTEX** itself, installed into an environment, a folder of its own.
#
# Two editors are described. **Spyder** is made for scientists and laid out like the MATLAB
# desktop, with the script, the console, the variables and the figures in one window; take it
# if you are new to Python. **VS Code** is a general editor for many languages, which also
# opens Jupyter notebooks. Both run the same scripts, so follow the section of one of them.
#
# It takes about fifteen minutes and needs an internet connection. No previous knowledge of
# Python is assumed; if you already work with Python, the short version is
# `pip install "mtex[all]"` into an environment with Python 3.12 or later.
#
# ## Step 1: Install Python
#
# Install **Python 3.14**. Any version from 3.12 on works, but take 3.14 even when a newer
# one is offered: a Python version released only a few months ago often lacks the compiled
# packages MTEX builds on.
#
# **Windows.** Open [python.org/downloads](https://www.python.org/downloads/) and click
# *get the standalone installer for Python 3.14*. Run the downloaded file, and on its first
# screen tick **Add python.exe to PATH** before clicking *Install Now*. Without that tick,
# the other programs will not find Python.
#
# **macOS.** Open [python.org/downloads](https://www.python.org/downloads/), download the
# macOS installer of Python 3.14 and run it. When it has finished, a Finder window with the
# new Python folder opens; double-click **Install Certificates.command** in it. Without this
# step, Python cannot download the MTEX sample data.
#
# **Linux.** Most distributions bring Python. Open a terminal and type `python3 --version`.
# A version of 3.12 or later is fine; on Debian and Ubuntu also install the package that
# creates environments, `sudo apt install python3-venv`. With an older Python, install a
# current one with [uv](https://docs.astral.sh/uv/), see *Other ways* below.
#
# To check the installation, open a terminal (on Windows: press the Windows key, type
# `cmd` and press Enter; on macOS: the program *Terminal*) and type
#
# ```
# python --version
# ```
#
# on Windows, or `python3 --version` on macOS and Linux. It should answer `Python 3.14.x`.
#
# ## Step 2 with Spyder
#
# **Install Spyder.** Download the installer for your system from
# [spyder-ide.org](https://www.spyder-ide.org/download) and run it with its default settings.
# On Linux it is a script, started in a terminal with `bash Spyder-Linux-x86_64.sh`.
#
# Spyder brings a Python of its own, which runs Spyder itself. MTEX goes into an
# **environment** made from the Python of step 1: a folder holding a copy of MTEX and
# everything MTEX needs. Spyder is then told to run your scripts with it.
#
# **Install MTEX.** Open a terminal and type, each line followed by Enter, on Windows
#
# ```
# python -m venv mtex-env
# mtex-env\Scripts\pip install "mtex[all]" spyder-kernels
# mtex-env\Scripts\python -c "import sys; print(sys.executable)"
# ```
#
# and on macOS and Linux
#
# ```
# python3 -m venv mtex-env
# mtex-env/bin/pip install "mtex[all]" spyder-kernels
# mtex-env/bin/python -c "import sys; print(sys.executable)"
# ```
#
# The first line makes the environment, the folder `mtex-env` in your home folder. The second
# installs MTEX with every optional part and `spyder-kernels`, through which Spyder runs your
# code, about 300 MB; wait until pip reports *Successfully installed*. The third prints the
# full path of the Python in the environment, for instance
# `C:\Users\Ada\mtex-env\Scripts\python.exe`. Copy this path.
#
# **Connect the two.** Start Spyder and click the wrench in its toolbar, which opens the
# *Preferences*. Choose **Python interpreter** on the left, then **Selected interpreter**,
# paste the path into the field below it and click **OK**. The console at the bottom right
# restarts with the Python of the environment. This is done once; every project uses it.
#
# **Make a project.** Choose *Projects > New Project...*, enter `mtex-first-steps` as *Project
# directory* and your documents folder as *Location*, and click **Create**. Spyder makes the
# folder, lists its files on the left and lets the console work in it.
#
# **Your first script.** Choose *File > New file...*. Spyder puts a few comment lines at the
# top; below them type
#
# ```python
# # %%
# from mtex import *
#
# # %%
# ebsd = mtexdata('forsterite')
# ebsd
#
# # %%
# plot(ebsd)
# ```
#
# and save the file as `first.py` in the project folder. A line `# %%` starts a **cell**, as
# `%%` starts a section in the MATLAB editor. Click into the first cell and press
# **Shift+Enter**: the cell runs in the *IPython Console* at the bottom right, and the cursor
# moves to the next cell. Press Shift+Enter twice more. The second cell downloads a sample
# EBSD map and shows its summary, the third draws the phase map in the *Plots* pane at the top
# right. The first run of many MTEX commands takes a few seconds longer than later ones: MTEX
# compiles its fast routines on first use and keeps them on disk for the next time.
#
# What you know from the MATLAB desktop is here:
#
# * **The command window** is the *IPython Console*. Type a command, for instance
#   `ebsd['Forsterite']`, and press Enter. It knows the variables of the cells you ran, the up
#   arrow brings back earlier commands, and `ebsd.` followed by the Tab key lists what `ebsd`
#   offers.
# * **The workspace** is the *Variable Explorer*, beside *Plots* at the top right.
# * **Run a section** is Ctrl+Enter, which stays in the cell, or Shift+Enter, which moves on.
#   **Run** is F5, which runs the whole script.
# * **Figure windows** that zoom and turn come after typing `%matplotlib qt` once in the
#   console; `%matplotlib inline` returns to the *Plots* pane.
# * **`clear all`** is *Consoles > Restart kernel*.
#
# **Orange triangles** beside the lines come from Spyder's check of the code, which does not
# look up the names `from mtex import *` brings along. The script runs all the same. To switch
# the check off, open the *Preferences*, choose *Completion and linting*, the tab *Linting*,
# and there **Disable linting**.
#
# Continue with *Working through the documentation* below.
#
# ## Step 2 with VS Code
#
# ### Install VS Code
#
# Download Visual Studio Code from [code.visualstudio.com](https://code.visualstudio.com/)
# and install it with its default settings. VS Code is a general editor; Python support
# comes as extensions:
#
# 1. Start VS Code and click the *Extensions* icon in the bar on the left (four small
#    squares), or press Ctrl+Shift+X (Cmd+Shift+X on macOS).
# 2. Search for **Python** and install the extension published by Microsoft.
# 3. Search for **Jupyter** and install the extension published by Microsoft.
#
# The first lets VS Code run Python, the second gives the interactive window in which a
# script runs piece by piece and shows its figures, as MATLAB's editor does with its
# sections.
#
# ### A project folder with MTEX
#
# Python keeps the packages a project uses in an **environment**: a folder, called `.venv`,
# inside the project folder, holding its own copy of MTEX and everything MTEX needs. It is
# the counterpart of adding MTEX to the MATLAB path, but per project, so a project keeps
# working when another one installs a different version. You create the environment once
# per project folder.
#
# 1. Create a folder for your analysis, for instance `Documents/mtex-first-steps`.
# 2. In VS Code choose *File > Open Folder...* and open it. VS Code asks whether you trust
#    the authors of the folder; answer **Yes, I trust the authors**. After any other answer
#    VS Code works in *Restricted Mode*, shown at the bottom left of the window, and does not
#    run Python: click **Restricted Mode** there and then *Trust*.
# 3. Press Ctrl+Shift+P (Cmd+Shift+P on macOS), type **Python: Create Environment** and
#    choose it. Choose **Venv**, then the Python 3.14 you installed in step 1. A folder
#    `.venv` appears in the file list on the left.
# 4. Open a terminal inside VS Code with *Terminal > New Terminal*. Its prompt starts with
#    `(.venv)`, which says the environment is active. Type
#
# ```
# pip install "mtex[all]" ipykernel
# ```
#
# and wait until pip reports *Successfully installed*. This downloads MTEX and about 300 MB
# of packages it builds on. The quotes matter: without them, some terminals misread the
# square brackets.
#
# If the prompt does not start with `(.venv)`, close the terminal with the bin icon at its
# right and open a new one. If `(.venv)` is still missing, call the pip of the environment
# by its path:
#
# ```
# .venv/bin/pip install "mtex[all]" ipykernel
# ```
#
# on macOS and Linux, and `.venv\Scripts\pip install "mtex[all]" ipykernel` on Windows.
#
# `mtex[all]` installs MTEX with every optional part: the compiled kernels (numba), the
# plotting (matplotlib), the HDF5 file formats (h5py), the 3D scenes (PyVista) and the
# import wizard (PySide6). A bare `pip install mtex` installs the computations only.
# `ipykernel` is what the interactive window runs your code with.
#
# ### Your first script
#
# Choose *File > New File...*, then *Python File*, and save it as `first.py` in the project
# folder. Type
#
# ```python
# # %%
# from mtex import *
#
# # %%
# ebsd = mtexdata('forsterite')
# ebsd
#
# # %%
# plot(ebsd)
# ```
#
# A line `# %%` starts a **cell**, as `%%` starts a section in the MATLAB editor. Click into
# the first cell and press **Shift+Enter**: the cell runs in the *Interactive* window that
# opens on the right, and the cursor moves to the next cell. The first time, VS Code asks
# for a kernel; choose the one named `.venv`. Press Shift+Enter twice more. The second cell
# downloads a sample EBSD map and shows its summary, the third draws the phase map.
#
# The first run of many MTEX commands takes a few seconds longer than later ones: MTEX
# compiles its fast routines on first use and keeps them on disk for the next time.
#
# A few habits help:
#
# * **Variables.** The *Variables* button in the toolbar of the interactive window lists
#   the variables and their sizes, like MATLAB's workspace.
# * **Run everything.** *Run All* in the toolbar above the script runs every cell. The
#   triangle at the top right, *Run Python File*, runs the script in the terminal instead;
#   there it shows no figures, so use it only for scripts that save their results, for
#   instance with `saveFigure('map.png')`.
# * **Figures in windows.** The interactive window shows figures as pictures. To get
#   separate figure windows that zoom and turn, as in MATLAB, run `%matplotlib qt` once in
#   the interactive window.
# * **Start afresh.** *Restart* in the toolbar of the interactive window clears all
#   variables, like MATLAB's `clear all`.
#
# ### The Python prompt: MATLAB's command window
#
# In MATLAB you type a command into the command window, press Enter and see the answer. In
# VS Code the same place is the input box at the bottom of the interactive window, marked
# *Type 'python' code here and press Shift+Enter to run*.
#
# 1. Click into the input box.
# 2. Type a command, for instance `ebsd['Forsterite']`.
# 3. Press **Shift+Enter**. A plain Enter starts a second line instead, so that a command
#    can span several lines.
#
# The command runs with the variables of the cells you ran before, so after the first
# script `ebsd` is known here, and a variable you define here is known in the next cell of
# the script. The answer, or the figure, appears above the input box. In the box, the up
# arrow brings back the commands you typed earlier, and typing `ebsd.` followed by Ctrl+Space
# lists what `ebsd` offers.
#
# To get a prompt without opening a script first, press Ctrl+Shift+P (Cmd+Shift+P on macOS)
# and choose **Jupyter: Create Interactive Window**. A new interactive window opens with its
# input box; choose the kernel named `.venv` if VS Code asks, and start with
#
# ```python
# from mtex import *
# ```
#
# The terminal at the bottom of VS Code is a second kind of prompt: it runs system commands
# such as `pip install`, not Python. Typing `python` there starts a plain Python prompt,
# marked `>>>`, which runs Python but shows no figures; leave it with `exit()`. Use the
# interactive window for MTEX and the terminal for installing.
#
# ## Working through the documentation
#
# Every page of this documentation is a script: the text you read, and the code between it,
# which produced every number and figure on the page. The best way to learn MTEX is to run a
# page yourself, section by section, and change it. MATLAB MTEX users know this from opening
# a documentation script in the MATLAB editor.
#
# **Get the page as a script.** In the console of Spyder, or the interactive window of VS
# Code, type
#
# ```python
# openDoc('EBSDTutorial')
# ```
#
# This writes the page *EBSD Tutorial* as the file `EBSDTutorial.py` into your project
# folder and opens it in the editor. The name of a page is the last part of its web address
# without `_py.html`: the page `.../EBSDTutorial_py.html` is `EBSDTutorial`. `openDoc()`
# without a name lists every page by chapter, and `openDoc('Tutorials')` the pages of one
# chapter. Instead of `openDoc` you can also click *download as script* at the top of a page
# on the website and save the file into your project folder. If you prefer notebooks,
# `openDoc('EBSDTutorial', notebook=True)` writes the page as `EBSDTutorial.ipynb` instead,
# which VS Code, JupyterLab and Jupyter Notebook open with the results below each cell.
#
# If the file does not open by itself, double-click it in the file list on the left. On macOS
# VS Code needs *Shell Command: Install 'code' command in PATH* from Ctrl+Shift+P to open files
# this way.
#
# **Read the script.** The page is cut into cells, each starting with a line `# %%`:
#
# * a cell marked `# %% [markdown]` is text of the page, its lines starting with `#`,
# * a cell marked `# %%` alone is code,
# * above each cell VS Code shows the small links *Run Cell*, *Run Above* and *Debug Cell*.
#
# **Run it cell by cell.** Click into the first cell and press **Shift+Enter** again and
# again. Every press runs one cell and moves on to the next. A code cell prints its results
# and draws its figures. A text cell appears as formatted text in the interactive window of VS
# Code; in Spyder you read it in the editor. So you rebuild the page as you go, and can
# compare it with the page on the website. The first cell that needs sample data downloads it,
# which takes a moment once.
#
# **Keep the order.** A cell uses the variables of the cells above it. When you jump ahead
# and a cell fails with `NameError: name 'ebsd' is not defined`, a cell above it has not
# run. Run the cells above it first; in VS Code *Run Above* on the cell does that.
#
# **Change things.** The script is your copy; edit a number, an option or a colour and press
# **Ctrl+Enter**, which runs the cell again without moving on. To see the effect of a change
# on everything below, continue with Shift+Enter from there. `openDoc` never overwrites a
# script you have already, so your changes are safe; `openDoc('EBSDTutorial',
# overwrite=True)` brings back the original.
#
# **Start over.** *Consoles > Restart kernel* in Spyder, or *Restart* in the toolbar of the
# interactive window in VS Code, forgets all variables; run the cells from the top again.
#
# **Where to start.** The chapter *Tutorials* goes through a whole analysis:
# [EBSD Tutorial](EBSDTutorial.html), [Grain Tutorial](GrainTutorial.html),
# [Grain Boundary Tutorial](BoundaryTutorial.html), then
# [Pole Figure Tutorial](PoleFigureTutorial.html) and [ODF Tutorial](ODFTutorial.html). For
# the ideas behind the commands continue with [MTEX Scripts](MTEXScripts.html). If you know
# MTEX from MATLAB, read [MTEX in MATLAB and in Python](MATLABtoPython.html) first.
#
# ## The import wizard
#
# The import wizard opens EBSD files in a window and writes the Python script that imports
# them; see [EBSD Import](EBSDImport.html). Start it from the console of Spyder, the
# interactive window of VS Code or a script with
#
# ```
# ebsd = importWizard()
# ```
#
# or from a terminal. With the environment of the Spyder section type
# `mtex-env/bin/mtex-wizard` on macOS and Linux and `mtex-env\Scripts\mtex-wizard` on Windows.
# In the terminal of VS Code, with `(.venv)` in the prompt, type `mtex-wizard`; without it
# `.venv/bin/mtex-wizard` on macOS and Linux and `.venv\Scripts\mtex-wizard` on Windows.
#
# ## Updating MTEX
#
# **Spyder.** Open a terminal, type
#
# ```
# mtex-env/bin/pip install --upgrade "mtex[all]"
# ```
#
# on macOS and Linux, or `mtex-env\Scripts\pip install --upgrade "mtex[all]"` on Windows, and
# choose *Consoles > Restart kernel* in Spyder.
#
# **VS Code.** In its terminal, with `(.venv)` in the prompt, type
#
# ```
# pip install --upgrade "mtex[all]"
# ```
#
# and restart the interactive window. Without `(.venv)` in the prompt, call pip by its path as
# when installing.
#
# `pip show mtex` in place of the `pip install` command tells the version you have.
#
# ## A second project
#
# **Spyder.** Choose *Projects > New Project...* again. The new project uses the same
# environment.
#
# **VS Code.** A new project folder needs its own environment: repeat *A project folder with
# MTEX* there. To use one environment for several folders instead, choose *Python: Select
# Interpreter* from
# Ctrl+Shift+P in the new folder and pick *Enter interpreter path...*, then the file
# `.venv/Scripts/python.exe` (Windows) or `.venv/bin/python` (macOS, Linux) of the first
# project.
#
# ## When something goes wrong
#
# **`python` is not recognized, or opens the Microsoft Store (Windows).** The tick *Add
# python.exe to PATH* was missed. Run the installer again, choose *Modify*, then *Next*, and
# tick *Add Python to environment variables*. Close and reopen every terminal and the editor
# afterwards.
#
# **`ModuleNotFoundError: No module named 'mtex'`.** The code runs in another Python than
# the one MTEX was installed into. In Spyder, the bottom of the window names the Python in
# use; set the path of the environment again under *Python interpreter* in the *Preferences*.
# In VS Code, click the kernel name at the top right of the interactive window and choose
# `.venv`. For its terminal, look at the bottom right of the VS Code window: it names the
# Python in use; click it and choose the one in `.venv`.
#
# **The console of Spyder reports that `spyder-kernels` is missing or has the wrong version.**
# Each version of Spyder needs a matching `spyder-kernels` in the environment. The message
# ends with the command that installs it. Type it in a terminal with
# `mtex-env\Scripts\pip` (Windows) or `mtex-env/bin/pip` (macOS, Linux) in place of `pip`, and
# restart the kernel.
#
# **The terminal refuses to activate the environment: *running scripts is disabled on this
# system* (Windows).** Windows forbids the activation script by default. Type once
#
# ```
# Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
# ```
#
# in the terminal of VS Code, confirm, and open a new terminal.
#
# **`CERTIFICATE_VERIFY_FAILED` when `mtexdata` downloads (macOS).** The step *Install
# Certificates.command* of step 1 was skipped. Open the folder *Applications > Python 3.14*
# and double-click it.
#
# **pip fails while building `finufft`.** finufft, which MTEX uses for its fast Fourier
# transforms, ships ready compiled for Windows on Intel and AMD processors, macOS 14 or later
# on Apple silicon and Linux on Intel and AMD processors. On other machines (an Intel Mac,
# Windows on ARM) pip tries to compile it, which needs a C++ compiler and FFTW; the
# [finufft installation notes](https://finufft.readthedocs.io/en/latest/install.html) explain
# how.
#
# **The import wizard reports missing system libraries (Linux).** The window of the wizard
# is drawn by Qt, which uses libraries of the system that pip does not install. The message
# names them and, for Debian and Ubuntu, ends with the `sudo apt install` command that
# installs them. On other distributions install the packages that hold the named libraries;
# `libxcb-cursor.so.0`, the one most often missing, is in `xcb-util-cursor` on Fedora and
# Arch Linux.
#
# **The interactive window asks to install `ipykernel`.** It was left out of the installation. Click
# *Install*, or type `pip install ipykernel` in the terminal.
#
# ## Other ways
#
# Nothing on this page is tied to an editor: MTEX runs in any Python environment, and the
# same `pip install "mtex[all]"` works in PyCharm, JupyterLab or a plain terminal.
#
# **Anaconda or Miniforge.** Create an environment and install MTEX into it with pip:
#
# ```
# conda create -n mtex python=3.14
# conda activate mtex
# pip install "mtex[all]" ipykernel
# ```
#
# In VS Code choose the interpreter or kernel named `mtex`. For Spyder, install
# `spyder-kernels` as well and choose the environment from the list under *Selected
# interpreter*.
#
# **uv.** [uv](https://docs.astral.sh/uv/) installs Python and the packages in one tool. In
# the project folder:
#
# ```
# uv init --python 3.14
# uv add "mtex[all]" ipykernel
# ```
#
# **The newest MTEX from GitHub.** Install from the repository instead of the release:
#
# ```
# pip install "mtex[all] @ git+https://github.com/mtex-toolbox/pymtex"
# ```
