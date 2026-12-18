#  Copyright © 2025 Bentley Systems, Incorporated
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Awaitable, Literal, TypeAlias
from uuid import UUID

from pydantic import ValidationError
from pydantic.type_adapter import TypeAdapter

from evo.common import APIConnector, HealthCheckType, IContext, Page, ServiceHealth
from evo.common.mcp import mcp_tool
from evo.common.utils import get_service_health, parse_order_by

from . import parse
from .data import (
    AddedInstanceUsers,
    BasicWorkspace,
    ImsGroup,
    ImsGroupDetail,
    ImsUser,
    InstanceGroup,
    InstanceRoleWithPermissions,
    InstanceUser,
    InstanceUserInvitation,
    InstanceUserWithEmail,
    OrderByOperatorEnum,
    UpdatedInstanceGroupMembers,
    User,
    UserRole,
    Workspace,
    WorkspaceOrderByEnum,
    WorkspaceRole,
)
from .endpoints.api import (
    AdminApi,
    GeneralApi,
    GroupsApi,
    InstanceGroupsApi,
    InstanceUsersApi,
    ThumbnailsApi,
    WorkspacesApi,
)
from .endpoints.models import (
    AddInstanceUsersRequest,
    CreateWorkspaceRequest,
    GeometryTypeEnum,
    Label,
    RoleEnum,
    UpdateInstanceGroupMembersRequest,
    UpdateInstanceUserRolesRequest,
    UpdateWorkspaceRequest,
    UserRoleMapping,
    UserRoleViaEmail,
)
from .endpoints.models import BoundingBox as PydanticBoundingBox
from .endpoints.models import UserRole as PydanticUserRole

WorkspaceOrderByLiteral: TypeAlias = Literal["name", "created_at", "updated_at", "user_role"]
OrderByOperatorLiteral: TypeAlias = Literal["asc", "desc"]


class WorkspaceAPIClient:
    """
    The Workspace Service API client.
    """

    def __init__(self, connector: APIConnector, org_id: UUID, *, preview_flags: Sequence[str] = ()) -> None:
        """Create a Workspace API client.

        :param connector: The API connector to use for making requests.
        :param org_id: The target organization ID.
        :param preview_flags: Pass one flag name or a sequence of names to opt in to specific preview features.
            Each workspace request includes the flags as a comma-separated list in the ``API-Preview`` header
            unless the method's ``api_preview`` argument overrides them for that request.
        """
        connector = connector.with_preview_flags(preview_flags)
        self._connector = connector
        self._org_id = org_id
        self._workspaces_api = WorkspacesApi(connector)
        self._admin_api = AdminApi(connector)
        self._general_api = GeneralApi(connector)
        self._thumbnails_api = ThumbnailsApi(connector)
        self._instance_users_api = InstanceUsersApi(connector)
        self._groups_api = GroupsApi(connector)
        self._instance_groups_api = InstanceGroupsApi(connector)

    @classmethod
    def from_context(cls, context: IContext, *, preview_flags: Sequence[str] = ()) -> WorkspaceAPIClient:
        """Create a WorkspaceAPIClient from the given context.

        The context must have a hub_url and org_id set.

        :param context: The context to create the client from.
        :param preview_flags: Pass one flag name or a sequence of names to opt in to specific preview features.
            Each workspace request includes the flags as a comma-separated list in the ``API-Preview`` header
            unless the method's ``api_preview`` argument overrides them for that request.
        :return: A WorkspaceAPIClient instance.
        """
        return cls(connector=context.get_connector().with_preview_flags(preview_flags), org_id=context.get_org_id())

    async def get_service_health(self, check_type: HealthCheckType = HealthCheckType.FULL) -> ServiceHealth:
        """Get the health of the workspace service.
        :param check_type: The type of health check to perform.
        :return: A ServiceHealth object.
        :raises EvoAPIException: If the API returns an unexpected status code.
        :raises ClientValueError: If the response is not a valid service health check response.
        """
        return await get_service_health(self._connector, "workspace", check_type=check_type)

    @mcp_tool(
        effect="read",
        description="List users and their roles in the specified workspace, optionally filtered by user ID.",
    )
    async def list_user_roles(
        self,
        workspace_id: UUID,
        filter_user_id: UUID | None = None,
    ) -> list[User]:
        response = await self._workspaces_api.list_user_roles(
            org_id=str(self._org_id),
            workspace_id=str(workspace_id),
            user_id=str(filter_user_id) if filter_user_id else None,
        )

        return [parse.user_model(item) for item in response.results]

    @mcp_tool(effect="read", description="Get the current user's role in the specified workspace.")
    async def get_current_user_role(
        self,
        workspace_id: UUID,
    ) -> UserRole:
        response = await self._workspaces_api.get_current_user_role(
            org_id=str(self._org_id),
            workspace_id=str(workspace_id),
        )

        return parse.user_role_model(response)

    @mcp_tool(effect="destructive", description="Set the workspace role for the specified user ID.")
    async def assign_user_role(
        self,
        workspace_id: UUID,
        user_id: UUID,
        role: WorkspaceRole,
    ) -> UserRole:
        assign_role_request = PydanticUserRole(user_id=user_id, role=RoleEnum[str(role.name)])
        response = await self._workspaces_api.assign_user_role(
            org_id=str(self._org_id),
            workspace_id=str(workspace_id),
            assign_role_request=assign_role_request,
        )

        return parse.user_role_model(response)

    @mcp_tool(effect="destructive", description="Set the workspace role for the specified user email address.")
    async def assign_user_role_by_email(
        self,
        workspace_id: UUID,
        email: str,
        role: WorkspaceRole,
    ) -> UserRole:
        assign_role_request = UserRoleViaEmail(email=email, role=RoleEnum[str(role.name)])
        response = await self._workspaces_api.assign_user_role(
            org_id=str(self._org_id),
            workspace_id=str(workspace_id),
            assign_role_request=assign_role_request,
        )

        return parse.user_role_model(response)

    @mcp_tool(effect="destructive", description="Remove the specified user's role from the workspace.")
    async def delete_user_role(
        self,
        workspace_id: UUID,
        user_id: UUID,
    ) -> None:
        await self._workspaces_api.delete_user_role(
            org_id=str(self._org_id),
            workspace_id=str(workspace_id),
            user_id=str(user_id),
        )

    async def list_workspaces(
        self,
        limit: int | None = None,
        offset: int | None = None,
        order_by: dict[WorkspaceOrderByEnum, OrderByOperatorEnum]
        | dict[WorkspaceOrderByLiteral, OrderByOperatorLiteral]
        | None = None,
        filter_created_by: UUID | None = None,
        created_at: str | None = None,
        updated_at: str | None = None,
        name: str | None = None,
        deleted: bool | None = None,
        filter_user_id: UUID | None = None,
    ) -> Page[Workspace]:
        parsed_order_by = parse_order_by(order_by)  # type: ignore
        if not offset:
            offset = 0
        response = await self._workspaces_api.list_workspaces(
            org_id=str(self._org_id),
            limit=limit,
            offset=offset,
            order_by=parsed_order_by,
            created_by=str(filter_created_by) if filter_created_by else None,
            created_at=created_at,
            updated_at=updated_at,
            name=name,
            deleted=deleted,
            user_id=str(filter_user_id) if filter_user_id else None,
        )

        return Page(
            offset=offset,
            limit=limit,
            total=response.links.total,
            items=[parse.workspace_model(item, self._org_id, self._connector.base_url) for item in response.results],
        )

    @mcp_tool(
        effect="read",
        description=(
            "List accessible workspaces in the current instance with optional filtering and sorting. "
            "Follows all remaining pages from offset; limit is the page size, not a total result cap."
        ),
    )
    async def list_all_workspaces(
        self,
        limit: int | None = None,
        offset: int | None = None,
        order_by: dict[WorkspaceOrderByEnum, OrderByOperatorEnum] | None = None,
        filter_created_by: UUID | None = None,
        created_at: str | None = None,
        updated_at: str | None = None,
        name: str | None = None,
        deleted: bool | None = None,
        filter_user_id: UUID | None = None,
    ) -> list[Workspace]:
        if order_by is None:
            order_by = {WorkspaceOrderByEnum.name: OrderByOperatorEnum.asc}
        if offset is None:
            offset = 0
        if limit is None:
            limit = 50

        first_page = await self.list_workspaces(
            limit=limit,
            offset=offset,
            order_by=order_by,
            filter_created_by=filter_created_by,
            created_at=created_at,
            updated_at=updated_at,
            name=name,
            deleted=deleted,
            filter_user_id=filter_user_id,
        )
        page_read_coroutines: list[Awaitable[Page[Workspace]]] = []

        for i in range(offset + limit, first_page.total, limit):
            page_read_coroutines.append(
                self.list_workspaces(
                    limit=limit,
                    offset=i,
                    order_by=order_by,
                    filter_created_by=filter_created_by,
                    created_at=created_at,
                    updated_at=updated_at,
                    name=name,
                    deleted=deleted,
                    filter_user_id=filter_user_id,
                )
            )

        remaining_pages = await asyncio.gather(*page_read_coroutines)
        workspaces = first_page.items() + [ws for page in remaining_pages for ws in page.items()]

        return workspaces

    async def list_workspaces_summary(
        self,
        limit: int | None = None,
        offset: int | None = None,
        order_by: dict[WorkspaceOrderByEnum, OrderByOperatorEnum]
        | dict[WorkspaceOrderByLiteral, OrderByOperatorLiteral]
        | None = None,
        filter_created_by: UUID | None = None,
        created_at: str | None = None,
        updated_at: str | None = None,
        name: str | None = None,
        deleted: bool | None = None,
        filter_user_id: UUID | None = None,
    ) -> Page[BasicWorkspace]:
        """
        Get an optionally paginated list of basic workspaces with optional filtering and sorting.

        This method provides faster performance than list_workspaces() or list_all_workspaces()
        by returning BasicWorkspace objects with minimal data instead of full Workspace objects.
        """
        parsed_order_by = parse_order_by(order_by)

        response = await self._workspaces_api.list_workspaces_summary(
            org_id=str(self._org_id),
            limit=limit,
            offset=offset,
            order_by=parsed_order_by,
            created_by=str(filter_created_by) if filter_created_by else None,
            created_at=created_at,
            updated_at=updated_at,
            name=name,
            deleted=deleted,
            user_id=str(filter_user_id) if filter_user_id else None,
        )

        return Page(
            offset=offset or 0,
            limit=limit or response.links.total,
            total=response.links.total,
            items=[parse.workspace_basic_model(item) for item in response.results],
        )

    @mcp_tool(
        effect="read",
        description="Get workspace metadata by ID in the current instance, optionally including a deleted workspace.",
    )
    async def get_workspace(self, workspace_id: UUID, deleted: bool = False) -> Workspace:
        response = await self._workspaces_api.get_workspace(
            org_id=str(self._org_id), workspace_id=str(workspace_id), deleted=deleted
        )
        return parse.workspace_model(response.root, self._org_id, self._connector.base_url)

    @mcp_tool(effect="destructive")
    async def delete_workspace(
        self,
        workspace_id: UUID,
    ) -> None:
        """Delete workspaces by workspace id.

        :param workspace_id: The workspace id to delete.

        :returns: An empty response.
        """
        await self._workspaces_api.delete_workspace(
            org_id=str(self._org_id),
            workspace_id=str(workspace_id),
        )

    @mcp_tool(effect="additive")
    async def create_workspace(
        self,
        name: str,
        bounding_box_coordinates: list[tuple[float, float]] | None = None,
        default_coordinate_system: str | None = None,
        description: str | None = None,
        labels: list[str] | None = None,
    ) -> Workspace:
        """Create a new workspace.

        :param name: The name of the workspace.
        :param bounding_box_coordinates: The coordinates list corresponding to the bounding box of the workspace.
            The coordinates list should be in the format of [[longitude, latitude], [longitude, latitude], ...]
        :param default_coordinate_system: The default coordinate system of the workspace.
        :param description: The description of the workspace.
        :param labels: The labels of the workspace.

        :returns: The created workspace response.
        """
        # apply validation on the values
        if description is None:
            description = ""
        if default_coordinate_system is None:
            default_coordinate_system = ""
        if labels is not None and len(labels) > 20:
            raise ValueError("The labels field must contain 20 or fewer items.")

        if bounding_box_coordinates is not None:
            try:
                bounding_box = PydanticBoundingBox(
                    type=GeometryTypeEnum.Polygon,
                    coordinates=[bounding_box_coordinates],
                )
            except ValidationError as e:
                raise ValueError(
                    "Invalid bounding box coordinates! Ensure that the bounding box coordinate is in the format of [[longitude, latitude], [longitude, latitude], ...]"
                ) from e
        else:
            bounding_box = None

        create_workspace_request = CreateWorkspaceRequest(
            name=name,
            bounding_box=bounding_box,
            default_coordinate_system=default_coordinate_system,
            description=description,
            labels=labels,
        )
        model = await self._workspaces_api.create_workspace(
            org_id=str(self._org_id), create_workspace_request=create_workspace_request
        )
        return parse.workspace_model(model.root, self._org_id, self._connector.base_url)

    @mcp_tool(effect="destructive")
    async def update_workspace(
        self,
        workspace_id: UUID,
        name: str | None = None,
        bounding_box_coordinates: list[tuple[float, float]] | None = None,
        default_coordinate_system: str | None = None,
        description: str | None = None,
        labels: list[str] | None = None,
    ) -> Workspace:
        """Update an existing workspace.

        :param workspace_id: The workspace id to update.
        :param name: The name of the workspace.
        :param bounding_box_coordinates: The coordinates list corresponding to the bounding box of the workspace.
            The coordinates list should be in the format of [[longitude, latitude], [longitude, latitude], ...]
        :param default_coordinate_system: The default coordinate system of the workspace.
        :param description: The description of the workspace.
        :param labels: The labels of the workspace.

        :returns: The updated workspace response.
        """
        # apply validation on the values
        update_workspace_request = UpdateWorkspaceRequest()
        if description is not None:
            update_workspace_request.description = description
        if default_coordinate_system is not None:
            update_workspace_request.default_coordinate_system = default_coordinate_system
        if name is not None:
            update_workspace_request.name = name
        if labels is not None:
            if len(labels) > 20:
                raise ValueError("The labels field must contain 20 or fewer items.")
            labels_adapter = TypeAdapter(list[Label])
            update_workspace_request.labels = labels_adapter.validate_python(labels)

        if bounding_box_coordinates is not None:
            try:
                bounding_box = PydanticBoundingBox(
                    type=GeometryTypeEnum.Polygon,
                    coordinates=[bounding_box_coordinates],
                )
                update_workspace_request.bounding_box = bounding_box
            except ValidationError as e:
                raise ValueError(
                    "Invalid bounding box coordinates! Ensure that the bounding box coordinate is in the format of [[longitude, latitude], [longitude, latitude], ...]"
                ) from e
        model = await self._workspaces_api.update_workspace(
            org_id=str(self._org_id), workspace_id=str(workspace_id), update_workspace_request=update_workspace_request
        )
        return parse.workspace_model(model.root, self._org_id, self._connector.base_url)

    @mcp_tool(effect="destructive")
    async def restore_deleted_workspace(self, workspace_id: UUID) -> None:
        """
        Restore a deleted workspace by workspace id.

        :param workspace_id: The workspace id to restore.
        """
        await self._workspaces_api.restore_soft_deleted_workspace(
            org_id=str(self._org_id),
            workspace_id=str(workspace_id),
            deleted="false",
        )

    async def list_instance_users(
        self, limit: int | None = None, offset: int | None = None
    ) -> Page[InstanceUserWithEmail]:
        """
        Returns a page of the list of instance users.

        :param limit: The maximum number of users to return.
        :param offset: The offset for pagination.

        :returns: A page of instance users with email addresses.
        """

        if offset is None:
            offset = 0
        if limit is None:
            limit = 50

        response = await self._instance_users_api.list_instance_users(
            org_id=str(self._org_id), limit=limit, offset=offset
        )

        if response.links.next:
            total = -1
        else:
            total = len(response.results) + offset

        return Page(
            offset=offset,
            limit=limit,
            total=total,
            items=[parse.instance_user_with_email_model(item) for item in response.results],
        )

    @mcp_tool(effect="read")
    async def list_all_instance_users(
        self, limit: int | None = None, offset: int | None = None
    ) -> list[InstanceUserWithEmail]:
        """
        Returns a complete list of all the instance users.
        :param limit: The maximum number of users to return per request.
        :param offset: The offset for pagination.

        :returns: A complete list of instance users with email addresses.
        """
        if offset is None:
            offset = 0
        if limit is None:
            limit = 50

        results: list[InstanceUserWithEmail] = []
        while True:
            # The endpoint does not return the total, so we can't do an asyncio.gather
            # like we did for the list_all_workspaces method.
            response = await self._instance_users_api.list_instance_users(
                org_id=str(self._org_id), offset=offset, limit=limit
            )

            results.extend([parse.instance_user_with_email_model(item) for item in response.results])

            if not response.links.next:
                return results
            offset += limit

    @mcp_tool(
        effect="destructive",
        description=(
            "Add users to the current instance or invite them by email, with role IDs for each email. "
            "For existing users, the supplied roles may overwrite their current roles. "
            "Check membership and roles before retrying."
        ),
    )
    async def add_users_to_instance(self, users: dict[str, list[UUID]]) -> AddedInstanceUsers:
        """
        Adds users to the instance.

        :param users: A dictionary mapping of user emails to their roles.
        :returns: A list of the users that were added and/or the invitations that were sent.
        """

        add_instance_users_request = AddInstanceUsersRequest(
            users=[UserRoleMapping(email=email, roles=roles) for email, roles in users.items()]
        )

        response = await self._instance_users_api.add_instance_users(
            org_id=str(self._org_id), add_instance_users_request=add_instance_users_request
        )

        return parse.add_instance_user_model(response)

    async def list_instance_user_invitations(
        self, limit: int | None = None, offset: int | None = None
    ) -> Page[InstanceUserInvitation]:
        """
        Returns a page of the list of instance user invitations.

        :param limit: The maximum number of invitations to return.
        :param offset: The offset for pagination.
        :returns: A page of instance user invitations.
        """

        if offset is None:
            offset = 0
        if limit is None:
            limit = 50
        response = await self._instance_users_api.list_instance_user_invitations(
            org_id=str(self._org_id), limit=limit, offset=offset
        )

        if response.links.next:
            total = -1
        else:
            total = len(response.results) + offset

        return Page(
            offset=offset,
            limit=limit,
            total=total,
            items=[parse.instance_user_invitation_model(item) for item in response.results],
        )

    @mcp_tool(effect="destructive")
    async def delete_instance_user_invitation(self, invitation_id: UUID) -> None:
        """
        Deletes an instance user invitation.
        :param invitation_id: The ID of the invitation to delete.
        """
        await self._instance_users_api.delete_instance_user_invitation(
            org_id=str(self._org_id), invitation_id=str(invitation_id)
        )

    @mcp_tool(effect="read")
    async def list_instance_roles(self) -> list[InstanceRoleWithPermissions]:
        """
        Returns the list of roles available in the instance.
        :returns: A list of instance user roles with their permissions.
        """

        response = await self._instance_users_api.list_instance_user_roles(org_id=str(self._org_id))
        return [parse.instance_user_role_model(item) for item in response.roles]

    @mcp_tool(effect="destructive")
    async def remove_instance_user(self, user_id: UUID) -> None:
        """
        Removes a user from the instance.
        :param user_id: The ID of the user to remove.
        """
        await self._instance_users_api.remove_instance_user(org_id=str(self._org_id), user_id=str(user_id))

    @mcp_tool(effect="destructive")
    async def update_instance_user_roles(self, user_id: UUID, roles: list[UUID]) -> InstanceUser:
        """
        Updates the roles of an instance user.

        :param user_id: The ID of the user to update.
        :param roles: The new roles to assign to the user.
        :returns: The updated instance user.
        """
        update_instance_user_roles_request = UpdateInstanceUserRolesRequest(user_id=user_id, roles=roles)
        response = await self._instance_users_api.update_instance_user_roles(
            org_id=str(self._org_id),
            user_id=str(user_id),
            update_instance_user_roles_request=update_instance_user_roles_request,
        )
        return parse.instance_user_model(response)

    @mcp_tool(effect="read")
    async def get_ims_users(self, email: str) -> list[ImsUser]:
        """Get IMS users matching an email address.

        :param email: The email address to search for.
        :returns: The matching IMS users.
        """
        response = await self._groups_api.get_ims_users(org_id=str(self._org_id), email=email)
        return [parse.ims_user_model(user) for user in response.users or []]

    @mcp_tool(effect="read")
    async def get_group_description(self, group_id: UUID, api_preview: str | None = None) -> ImsGroupDetail:
        """Get IMS group details.

        :param group_id: The IMS group ID.
        :param api_preview: Preview API opt-in value.
        :returns: The IMS group details.
        """
        response = await self._groups_api.get_group_description(
            org_id=str(self._org_id), group_id=str(group_id), api_preview=api_preview
        )
        return parse.ims_group_detail_model(response)

    @mcp_tool(effect="read")
    async def list_ims_group_members(self, group_id: UUID, api_preview: str | None = None) -> list[ImsUser]:
        """List the users in an IMS group.

        :param group_id: The IMS group ID.
        :param api_preview: Preview API opt-in value.
        :returns: The IMS group members.
        """
        response = await self._groups_api.list_ims_group_members(
            org_id=str(self._org_id), group_id=str(group_id), api_preview=api_preview
        )
        return [parse.ims_user_model(user) for user in response.users or []]

    @mcp_tool(effect="read")
    async def list_ims_groups(self, api_preview: str | None = None) -> list[ImsGroup]:
        """List IMS groups in the organization.

        :param api_preview: Preview API opt-in value.
        :returns: The IMS groups.
        """
        response = await self._groups_api.list_ims_groups(org_id=str(self._org_id), api_preview=api_preview)
        return [parse.ims_group_model(group) for group in response]

    @mcp_tool(effect="read")
    async def list_instance_groups(self, api_preview: str | None = None) -> list[InstanceGroup]:
        """List instance groups.

        :param api_preview: Preview API opt-in value.
        :returns: The instance groups.
        """
        response = await self._instance_groups_api.list_instance_groups(
            org_id=str(self._org_id), api_preview=api_preview
        )
        return [parse.instance_group_model(group) for group in response.groups]

    @mcp_tool(effect="destructive")
    async def update_instance_group_members(
        self, group_id: UUID, ims_groups: list[str], api_preview: str | None = None
    ) -> UpdatedInstanceGroupMembers:
        """Update the IMS groups assigned to an instance group.

        :param group_id: The instance group ID.
        :param ims_groups: The IMS group IDs to assign.
        :param api_preview: Preview API opt-in value.
        :returns: The updated instance group members and invitations.
        """
        request = UpdateInstanceGroupMembersRequest(ims_groups=ims_groups)
        response = await self._instance_groups_api.update_instance_group_members(
            org_id=str(self._org_id),
            group_id=str(group_id),
            update_instance_group_members_request=request,
            api_preview=api_preview,
        )
        return parse.updated_instance_group_members_model(response)

    async def get_thumbnail(self, workspace_id: UUID) -> bytearray:
        """
        Gets the thumbnail image for a workspace.

        :param workspace_id: The ID of the workspace to get the thumbnail for.
        :returns: The thumbnail image as bytes.
        """
        return await self._thumbnails_api.get_thumbnail(
            org_id=str(self._org_id),
            workspace_id=str(workspace_id),
            additional_headers={"Accept": "image/jpeg, image/png"},
        )

    async def put_thumbnail(self, workspace_id: UUID, thumbnail: bytearray) -> None:
        """
        uploads the thumbnail image for a workspace.
        :param workspace_id: The ID of the workspace to upload the thumbnail for.
        :param thumbnail: The thumbnail image as a byte array.
        """
        if thumbnail[:3] == bytearray(b"\xff\xd8\xff"):
            content_type = "image/jpeg"
        else:
            content_type = "image/png"  # workspace will validate regardless

        await self._thumbnails_api.put_thumbnail(
            org_id=str(self._org_id),
            workspace_id=str(workspace_id),
            body=thumbnail,
            additional_headers={"Content-Type": content_type},
        )

    @mcp_tool(effect="destructive")
    async def delete_thumbnail(self, workspace_id: UUID) -> None:
        """
        deletes the thumbnail image for a workspace.
        :param workspace_id: The ID of the workspace to delete the thumbnail for.
        """

        await self._thumbnails_api.delete_workspace_thumbnail(org_id=str(self._org_id), workspace_id=str(workspace_id))
