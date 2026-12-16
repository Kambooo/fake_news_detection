"""Claim checking: /verify-claims and the saved checks.

A separate endpoint, not part of /predict, so predictions stay fast; the
frontend calls it only when the user asks, because it sends sentences of the
article to outside services (Wikipedia, and Google Fact Check Tools if a key
is set). Results are saved to the claim_checks table, never to predictions.
"""

import logging
import math

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.database.db import get_db
from app.database.models import ClaimCheck
from app.schemas.claims import ClaimCheckDetail, ClaimCheckPage, ClaimCheckResponse
from app.schemas.prediction import PREVIEW_LENGTH, ArticleText
from app.services import claims
from app.services.claims.verify import EvidenceUnavailableError

logger = logging.getLogger(__name__)

router = APIRouter(tags=["claims"])

NOT_FOUND = {404: {"description": "No claim check with this id"}}


@router.post(
    "/verify-claims",
    response_model=ClaimCheckResponse,
    responses={
        503: {"description": "The claim check is not installed or switched off"},
        504: {"description": "No evidence source could be reached"},
    },
)
def verify_claims(request: ArticleText, db: Session = Depends(get_db)):
    """Check the article's factual claims against outside evidence.

    Returns a verdict per claim (SUPPORTED, CONTRADICTED or
    NOT_ENOUGH_EVIDENCE) with its evidence and scores, and the counts; no
    overall FAKE/REAL verdict. With cached evidence it takes about 1-2 s on a
    GPU and 5-8 s on a CPU. Uncached, each claim needs two Wikipedia requests,
    and Wikipedia allows only 10 a minute unless CLAIM_CHECK_USER_AGENT has
    contact details, so the time limit of 90 s per article can stop the
    check early (the remaining claims are marked as not checked).
    """
    try:
        checker = claims.get_checker()
    except claims.ClaimCheckUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    try:
        result = checker.check(request.text)
    except EvidenceUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(exc))

    summary = result["summary"]
    row = ClaimCheck(
        article=request.text,
        results=result,
        claims_checked=summary["claims_checked"],
        supported=summary["supported"],
        contradicted=summary["contradicted"],
        not_enough_evidence=summary["not_enough_evidence"],
        processing_ms=result["processing_ms"],
        nli_model=result["versions"]["nli_model"],
    )
    db.add(row)
    db.commit()
    logger.info(
        "verify-claims id=%s claims=%d supported=%d contradicted=%d ms=%.0f",
        row.id, summary["claims_checked"], summary["supported"],
        summary["contradicted"], result["processing_ms"],
    )
    return {"id": row.id, **result}


@router.get("/claim-checks", response_model=ClaimCheckPage)
def list_claim_checks(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    """Saved claim checks, newest first, with a preview of each article."""
    total = db.query(func.count(ClaimCheck.id)).scalar()
    rows = (
        db.query(ClaimCheck)
        .order_by(ClaimCheck.created_at.desc(), ClaimCheck.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    items = [
        {
            "id": row.id,
            "created_at": row.created_at,
            "preview": row.article[:PREVIEW_LENGTH],
            "article_length": len(row.article),
            "claims_checked": row.claims_checked,
            "supported": row.supported,
            "contradicted": row.contradicted,
            "not_enough_evidence": row.not_enough_evidence,
            "processing_ms": row.processing_ms,
        }
        for row in rows
    ]
    return {
        "items": items,
        "total": total,
        "page": page,
        "page_size": page_size,
        "pages": math.ceil(total / page_size) if total else 0,
    }


def _get(db, check_id):
    row = db.get(ClaimCheck, check_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Claim check not found.")
    return row


@router.get("/claim-checks/{check_id}", response_model=ClaimCheckDetail, responses=NOT_FOUND)
def get_claim_check(check_id: int, db: Session = Depends(get_db)):
    """One saved claim check with the full article and results."""
    row = _get(db, check_id)
    return {"id": row.id, "created_at": row.created_at, "article": row.article, **row.results}


@router.delete(
    "/claim-checks/{check_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses=NOT_FOUND,
)
def delete_claim_check(check_id: int, db: Session = Depends(get_db)):
    db.delete(_get(db, check_id))
    db.commit()
    logger.info("deleted claim check id=%s", check_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
