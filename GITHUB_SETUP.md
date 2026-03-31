# GitHub Setup Guide for TSSQ

## Step 1: Create GitHub Repository

1. Go to https://github.com/new
2. Repository name: `tssq`
3. Description: `Task-Specific Sensitivity Quantization for Edge LLM Deployment`
4. Make it **Public** (for Colab badge to work)
5. Do NOT initialize with README (we already have one)
6. Click **Create repository**

## Step 2: Get Personal Access Token

1. Go to https://github.com/settings/tokens
2. Click **Generate new token (classic)**
3. Note: "TSSQ Git Push"
4. Expiration: 30 days
5. Scopes: Check `repo` (full control)
6. Click **Generate token**
7. **COPY THE TOKEN** (you won't see it again!)

## Step 3: Push to GitHub

Run these commands in your terminal:

```bash
cd /home/xiaoming/vision/tssq

# Add remote (replace YOUR_USERNAME and TOKEN)
git remote add origin https://YOUR_USERNAME:TOKEN@github.com/YOUR_USERNAME/tssq.git

# Push to GitHub
git push -u origin main
```

## Step 4: Verify

1. Go to `https://github.com/YOUR_USERNAME/tssq`
2. You should see all files:
   - README.md
   - colab/TSSQ_Profiling.ipynb
   - tssq/ (core library)
   - scripts/ (CLI tools)

## Step 5: Update Colab Badge

Edit `README.md` and replace `YOUR_USERNAME` with your actual GitHub username:

```markdown
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/tssq/blob/main/colab/TSSQ_Profiling.ipynb)
```

Then commit and push:

```bash
git add README.md
git commit -m "Update Colab badge with correct username"
git push
```

## Step 6: Test Colab

1. Click the Colab badge in your README
2. Runtime → Change runtime type → GPU
3. Runtime → Run all
4. Verify it runs successfully

## Alternative: Using GitHub CLI

If you have `gh` installed:

```bash
# Login
ght auth login

# Create repo and push
gh repo create tssq --public --source=. --push
```

## Troubleshooting

### "remote: Permission denied"
- Check your token has `repo` scope
- Make sure you're using the correct username

### "fatal: repository not found"
- The repository must be created on GitHub first
- Check the URL is correct

### Large file warnings
- Model files (*.bin, *.safetensors) are gitignored
- Only code and results should be in git
