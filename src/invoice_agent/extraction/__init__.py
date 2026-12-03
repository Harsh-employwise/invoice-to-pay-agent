from invoice_agent.config import Settings
from invoice_agent.extraction.base import ExtractionError, InvoiceExtractor
from invoice_agent.extraction.offline import OfflineExtractor


def build_extractor(settings: Settings) -> InvoiceExtractor:
    """Pick the Azure extractor when configured (or forced), else the offline one."""
    use_azure = settings.extractor_mode == "azure" or (
        settings.extractor_mode == "auto" and settings.azure_di_configured
    )
    if use_azure:
        if not settings.azure_di_configured:
            raise ExtractionError("EXTRACTOR_MODE=azure but AZURE_DI_ENDPOINT/KEY are not set")
        from invoice_agent.extraction.azure_di import AzureDocumentIntelligenceExtractor

        assert settings.azure_di_endpoint and settings.azure_di_key
        return AzureDocumentIntelligenceExtractor(
            settings.azure_di_endpoint,
            settings.azure_di_key.get_secret_value(),
            settings.azure_di_model_id,
        )
    return OfflineExtractor()


__all__ = ["ExtractionError", "InvoiceExtractor", "OfflineExtractor", "build_extractor"]
