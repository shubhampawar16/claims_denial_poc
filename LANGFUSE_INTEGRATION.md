# Langfuse Integration Summary

## ✅ Integration Complete

Successfully integrated **Langfuse** LLM observability into `claims_denial_main.py` to track all LLM interactions, token usage, latency, and model performance.

## What Was Changed

### 1. **Langfuse Initialization** (Lines 22-34)
Added Langfuse callback handler initialization:
- Loads credentials from `.env` file (LANGFUSE_SECRET_KEY, LANGFUSE_PUBLIC_KEY, LANGFUSE_BASE_URL)
- Creates a `LangfuseCallbackHandler` instance
- Gracefully handles missing package with fallback
- Sets `LANGFUSE_AVAILABLE` flag for conditional tracking

```python
from langfuse.callback import CallbackHandler as LangfuseCallbackHandler
langfuse_handler = LangfuseCallbackHandler(
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    host=os.getenv("LANGFUSE_BASE_URL")
)
```

### 2. **Tracking Integration Points**
Added Langfuse callback handlers to all LLM invocations:

#### **DenialAnalyzer.analyze_denial()** (Lines 143-165)
```python
if LANGFUSE_AVAILABLE and langfuse_handler:
    result = chain.invoke(invoke_params, config={"callbacks": [langfuse_handler]})
else:
    result = chain.invoke(invoke_params)
```
- Tracks denial analysis LLM calls
- Monitors token usage and latency for analysis operations

#### **AppealLetterGenerator.generate_letter()** (Lines 224-248)
- Tracks appeal letter generation
- Monitors creative text generation performance

#### **PDFValidator.validate_pdf_content()** (Lines 420-438)
- Tracks PDF validation LLM calls
- Monitors document classification accuracy

#### **PDFClaimExtractor.extract_claim_info()** (Lines 497-516)
- Tracks claim information extraction
- Monitors structured data extraction performance

### 3. **UI Status Indicator** (Lines 582-589)
Added visual feedback in Streamlit sidebar:
```python
if LANGFUSE_AVAILABLE and langfuse_handler:
    st.success("✅ **Langfuse Tracking:** Active")
    st.caption(f"📊 Monitoring LLM calls at {os.getenv('LANGFUSE_BASE_URL', 'localhost:3000')}")
else:
    st.warning("⚠️ **Langfuse Tracking:** Disabled")
```

## Configuration

Add the following to your `.env` file (see `.env.example`):
```env
LANGFUSE_SECRET_KEY="sk-lf-your-secret-key"
LANGFUSE_PUBLIC_KEY="pk-lf-your-public-key"
LANGFUSE_BASE_URL="http://localhost:3000"
```

## Installation

To enable Langfuse tracking:
```bash
pip install langfuse
```

## What Gets Tracked

### 1. **LLM Calls**
   - Model: value of `GROQ_MODEL` (default `openai/gpt-oss-120b`)
   - Provider: Groq
   - Timestamps for each operation

### 2. **Token Usage**
   - Input tokens per call
   - Output tokens per call
   - Total tokens consumed
   - Cost estimation (if configured)

### 3. **Performance Metrics**
   - Latency per LLM call
   - End-to-end operation time
   - Bottleneck identification

### 4. **Operation Types Tracked**
   - **PDF Validation**: Document type classification
   - **Claim Extraction**: Structured data extraction from PDFs
   - **Denial Analysis**: Root cause analysis and categorization
   - **Appeal Generation**: Professional letter drafting

### 5. **Trace Information**
   - Complete request/response chains
   - Error tracking and debugging
   - Quality metrics over time

## Benefits

✅ **Full Observability**: Complete visibility into LLM behavior  
✅ **Performance Monitoring**: Identify slow operations and bottlenecks  
✅ **Debugging**: Track failures, errors, and edge cases  
✅ **Cost Management**: Monitor and optimize token usage  
✅ **Quality Analysis**: Analyze output quality trends  
✅ **Non-intrusive**: Works seamlessly, degrades gracefully when disabled

## Usage

### 1. Start Langfuse Server
Ensure your Langfuse instance is running:
```bash
# Your Langfuse server should be accessible at http://localhost:3000
```

### 2. Run the Application
```bash
streamlit run claims_denial_main.py
```

### 3. View Tracking Data
- Open Langfuse dashboard: `http://localhost:3000`
- Navigate to **Traces** to see all LLM calls
- Analyze:
  - Token usage per operation
  - Latency metrics
  - Success/failure rates
  - Cost breakdown

## Implementation Pattern

All LLM invocations follow this pattern:

```python
# Prepare parameters
invoke_params = {
    "param1": value1,
    "param2": value2,
}

# Add Langfuse callback if available
if LANGFUSE_AVAILABLE and langfuse_handler:
    result = chain.invoke(invoke_params, config={"callbacks": [langfuse_handler]})
else:
    result = chain.invoke(invoke_params)
```

**Benefits of this pattern:**
- ✅ Tracking works when Langfuse is installed
- ✅ Application works normally when Langfuse is not available
- ✅ No breaking changes to existing functionality
- ✅ Zero performance impact when disabled

## Tracked Operations

| Operation | Method | Purpose |
|-----------|--------|---------|
| PDF Validation | `PDFValidator.validate_pdf_content()` | Classify document type |
| Claim Extraction | `PDFClaimExtractor.extract_claim_info()` | Extract structured claim data |
| Denial Analysis | `DenialAnalyzer.analyze_denial()` | Analyze denial reasons |
| Appeal Generation | `AppealLetterGenerator.generate_letter()` | Generate appeal letters |

## Next Steps

1. ✅ **Integration Complete**
2. 🧪 **Test the Application**
   ```bash
   streamlit run claims_denial_main.py
   ```
3. 📊 **Verify Tracking**
   - Upload a PDF or enter claim data
   - Check Langfuse dashboard for traces
4. 📈 **Set Up Dashboards** (Optional)
   - Create custom views in Langfuse
   - Set up alerts for performance thresholds
5. 💰 **Configure Cost Tracking** (Optional)
   - Add pricing information in Langfuse
   - Monitor costs per operation

## Troubleshooting

### Langfuse Not Tracking
- Verify Langfuse server is running at the configured URL
- Check `.env` file has correct credentials
- Ensure `langfuse` package is installed: `pip install langfuse`

### Application Still Works Without Langfuse
- This is expected behavior!
- The integration gracefully degrades when Langfuse is unavailable
- Check sidebar for tracking status indicator

## Notes

- ✅ **Backward Compatible**: App works with or without Langfuse
- ✅ **Zero Breaking Changes**: All existing functionality preserved
- ✅ **Automatic Tracking**: No manual instrumentation needed
- ✅ **Production Ready**: Safe to deploy with or without Langfuse enabled
